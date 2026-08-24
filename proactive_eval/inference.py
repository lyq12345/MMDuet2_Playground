import collections, math, json, copy, re, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from dataclasses import asdict, dataclass, field
from tqdm import tqdm
from PIL import Image
import numpy as np
import torch
import transformers
from transformers import TrainingArguments, HfArgumentParser
from transformers import AutoProcessor
from torchvision.io import read_video

from qwen_vl_utils import process_vision_info
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
import logging

logger = transformers.logging.get_logger('inference')
logger.setLevel(logging.INFO)


@dataclass
class ProactiveTestArguments(TrainingArguments):
    llm_pretrained: str = 'Qwen/Qwen2.5-VL-3B-Instruct'
    attn_implementation: str = 'flash_attention_2'
    system_prompt: str = "You are a helpful assistant. Your task is to answer questions based on continuously incoming video frames. Your responses should include information from the video since your last reply (if any). If the information in this segment of the video cannot answer the question, output \"NO REPLY\"."
    is_online_model: bool = True
    input_assistant_turns: bool = False
    test_fname: str = ''
    output_fname: str = ''
    start_idx: int = 0
    end_idx: int = None
    frame_interval: float = None

    # generation arguments
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 40


def get_args():
    args, = HfArgumentParser(ProactiveTestArguments).parse_args_into_dataclasses()
    return args


# tailored for timechat-online (or, say, Qwen-2.5 VL)
class ProactiveInferenceClient:
    def __init__(self, args=None, model=None, processor=None) -> None:
        self.args = args
        
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            torch_dtype = torch.bfloat16
        elif torch.cuda.is_available():
            # V100: native fp16 only. is_bf16_supported() can be True via emulation.
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        print(f"loading model with torch_dtype={torch_dtype}")
        self.model = model if model is not None else Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.llm_pretrained, torch_dtype=torch_dtype, attn_implementation=args.attn_implementation,
            use_cache=True,
        ).eval().to('cuda:0')
        self.processor = processor if processor is not None else AutoProcessor.from_pretrained(
            args.llm_pretrained
        )
        self.system_prompt = args.system_prompt
        logger.info("using system prompt:" + self.system_prompt)
        self.input_assistant_turns = args.input_assistant_turns
        logger.info(f"using assistant turns in input: {self.input_assistant_turns}")

        self.do_sample = args.do_sample
        self.temperature = args.temperature
        self.top_k = args.top_k

        self.history = list()
        self.prev_frame_before_token_drop = None    # for dynamic token drop
        self.must_reply_prompt = "I must reply.\n"
        self.prev_image_inputs = list()
        self.prev_video_inputs = list()
        self.all_keep_masks = list()
        self.reset()

    def set_fps(self, fps=None, frame_interval=None):
        assert fps is not None or frame_interval is not None
        assert not (fps is not None and frame_interval is not None)
        if fps is not None:
            self.frame_fps = fps
            self.frame_interval = 1 / self.frame_fps
        else:
            self.frame_interval = frame_interval
            self.frame_fps = 1 / self.frame_interval

    def reset(self, ):
        self.query_queue = collections.deque()
        self.frame_embeds_queue = collections.deque()
        self.video_time = 0
        self.frame_idx = 0
        self.video_tensor = None
        self.past_key_values = None
        self.history = list()
        self.prev_frame_before_token_drop = None

        self.prev_image_inputs = list()
        self.prev_video_inputs = list()
        self.all_keep_masks = list()
        if hasattr(self.model, 'reset_status'):
            self.model.reset_status()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def input_query_stream(self, conversation):
        if conversation[0]['role'] != 'system':
            self.query_queue.append({'role': 'system', 'content': self.system_prompt})
        else:
            logger.info(f"using system prompt in data instead of default system prompt: {conversation[0]['content']=}")
            self.query_queue.append(conversation[0])
            del conversation[0]
        for turn in conversation:
            if self.input_assistant_turns or turn['role'] == 'user':
                self.query_queue.append(turn)

    def _recursive_stat_num_frames(self, inputs):
        num_frames = 0
        if isinstance(inputs, (list, tuple)):
            for input in inputs:
                if isinstance(input, (torch.Tensor, Image.Image, np.ndarray)):
                    num_frames += 1
                elif isinstance(input, (list, tuple)):
                    num_frames += self._recursive_stat_num_frames(input)
        return num_frames

    def _format_new_turns(self, turns, add_generation_prompt=True):
        """Format continuation turns without injecting a default system prompt."""
        parts = []
        for message in turns:
            parts.append(f"<|im_start|>{message['role']}\n")
            content = message['content']
            if isinstance(content, str):
                parts.append(content)
            else:
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get('type') == 'image' or 'image' in item:
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    elif item.get('type') == 'video' or 'video' in item:
                        parts.append("<|vision_start|><|video_pad|><|vision_end|>")
                    elif 'text' in item:
                        parts.append(item['text'])
            parts.append("<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return ''.join(parts)

    def _encode_query(self, debug_print=False):
        newly_added_turns = list()
        while True:
            query = self.query_queue.popleft()
            self.history.append(query)
            newly_added_turns.append(query)
            # we don't need reply after system prompt, or the test data clearly specified that we do not need to reply now
            if query['role'] in ['system', 'assistant'] or query.get('skip_inference', False):
                pass
            # otherwise, we need to break the data loading loop, let the model encode the conversation turns loaded and start to generate replies
            else:
                break

        new_image_inputs, new_video_inputs = process_vision_info(newly_added_turns)
        num_frames = self._recursive_stat_num_frames(new_image_inputs) + self._recursive_stat_num_frames(new_video_inputs)
        self.video_time += num_frames * self.frame_interval
        self.history[-1]['time'] = self.video_time

        # Incremental encoding: only new turns/images go to the processor. Transformers 4.49
        # computes cache_position as arange(0, L)[past_len:], so left-pad input_ids to
        # past_len + new_len and it will slice out exactly the new tokens.
        if self.past_key_values is None:
            text = self.processor.apply_chat_template(
                self.history, tokenize=False, add_generation_prompt=True,
            )
        else:
            text = self._format_new_turns(newly_added_turns, add_generation_prompt=True)
        if query.get('must_reply', False):
            text += self.must_reply_prompt
        if debug_print:
            print("DEBUG text before generate:", text)

        inputs = self.processor(
            text=[text],
            images=new_image_inputs,
            videos=new_video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda:0")

        past = self.past_key_values
        if past is not None:
            past_len = past.get_seq_length()
            pad_id = self.processor.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.processor.tokenizer.eos_token_id
            pad_ids = torch.full(
                (1, past_len), pad_id, dtype=inputs.input_ids.dtype, device=inputs.input_ids.device,
            )
            pad_mask = torch.zeros(
                (1, past_len), dtype=inputs.attention_mask.dtype, device=inputs.attention_mask.device,
            )
            inputs['input_ids'] = torch.cat([pad_ids, inputs.input_ids], dim=1)
            inputs['attention_mask'] = torch.cat([pad_mask, inputs.attention_mask], dim=1)

        model_output = self.model.generate(
            **inputs,
            max_new_tokens=512,
            past_key_values=past,
            return_dict_in_generate=True,
            drop_method='none', drop_threshold=1.0, drop_absolute=True,
            do_sample=self.do_sample, temperature=self.temperature, top_k=self.top_k
        )

        self.past_key_values = model_output.past_key_values
        output_token_ids = model_output.sequences
        output_token_ids = output_token_ids[:, inputs.input_ids.size(1):]
        reply_text = self.processor.batch_decode(output_token_ids, skip_special_tokens=True)[0]
        if query.get('must_reply', False):
            reply_text = self.must_reply_prompt + reply_text
        self.history.append({'role': 'assistant', 'content': reply_text, 'time': self.video_time})

        if debug_print: 
            print("kvcache length now:", self.past_key_values.get_seq_length())

    def inference(self, debug_print=False):
        while self.query_queue:
            self._encode_query(debug_print=debug_print)
        return {'conversation': copy.deepcopy(self.history), 'drop_ratio': copy.deepcopy(self.model.model.all_drop_ratios)}


class DoNothingDataCollator:
    def __call__(self, batch):
        # Since batch size is 1, just return the first (and only) element
        return batch[0]


def round_numbers(data, n):
    if isinstance(data, list):
        return [round_numbers(d, n) for d in data]
    elif isinstance(data, dict):
        return {k: round_numbers(v, n) for k, v in data.items()}
    elif isinstance(data, float):
        return round(data, n)
    return data


def post_process_conversation_for_print(conversation):
    no_reply_text= "NO REPLY"
    # remove images from user turns
    new_conversation = list()
    for turn in conversation:
        if isinstance(turn['content'], list):
            res = ''
            for content in turn['content']:
                if 'text' in content:
                    res += content['text'].strip()
            turn['content'] = res
        if turn['role'] == 'assistant':
            if turn['content'] != no_reply_text:
                new_conversation.append(turn)
        elif turn['role'] == 'user':
            if turn['content']:
                new_conversation.append(turn)
    return new_conversation


def main():
    args = get_args()
    print(args)
    data_list = json.load(open(args.test_fname))
    args.end_idx = len(data_list) if args.end_idx is None else args.end_idx

    existing_question_ids = set()
    if os.path.exists(args.output_fname):
        for line in open(args.output_fname):
            existing_question_ids.add(json.loads(line)['question_id'])
        print(f"found {len(existing_question_ids)} existing question ids in {args.output_fname}")

    f_out = open(args.output_fname, 'a')
    wrapper = ProactiveInferenceClient(args)

    if args.frame_interval is not None:
        frame_interval = args.frame_interval
        print(f"setting frame_interval={frame_interval} from --frame_interval")
    elif '2_sec_per_frame' in args.test_fname:
        print("setting 2_sec_per_frame for testing, parsed from test_fname")
        frame_interval = 2
    elif '1_sec_per_frame' in args.test_fname:
        print("setting 1_sec_per_frame for testing, parsed from test_fname")
        frame_interval = 1
    elif '0.5_sec_per_frame' in args.test_fname:
        print("setting 0.5_sec_per_frame for testing, parsed from test_fname")
        frame_interval = 0.5
    elif '2fps' in args.test_fname or 'magqa-2fps' in args.test_fname:
        print("setting 0.5s/frame (2fps) from test_fname")
        frame_interval = 0.5
    else:
        print(f"fps not specified in {args.test_fname}, defaulting to 1s/frame")
        frame_interval = 1
    print(f"setting {frame_interval=} for testing on {args.test_fname=}")
    wrapper.set_fps(frame_interval=frame_interval)

    for example_i, example in enumerate(tqdm(data_list)):
        if example['question_id'] in existing_question_ids:
            print(f"question {example['question_id']} already exists in {args.output_fname}, skip")
            continue
        if example_i < args.start_idx: continue
        if example_i >= args.end_idx: break
        wrapper.reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        wrapper.input_query_stream(example['conversation'])
        model_outputs = wrapper.inference(debug_print=False)
        res = {
            'question_id': example['question_id'],
            # 'model_response_list': [turn for turn in model_outputs['conversation'] if turn['role'] == 'assistant'],
            'model_response_list': post_process_conversation_for_print(model_outputs['conversation']),   # keep the user turns for easier human inspection of data quality
            'drop_ratio_list': model_outputs['drop_ratio'],
        }
        f_out.write(json.dumps(res) + '\n')
        f_out.flush()
    f_out.close()


if __name__ == '__main__':
    main()