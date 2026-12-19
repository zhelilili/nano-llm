import argparse

from nanovllm.llm import LLM
from tokenizers.decoders import DecodeStream
from nanovllm.scheduler import Scheduler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    llm = LLM("~/huggingface/Qwen3-0.6B", device=args.device)
    scheduler = Scheduler(llm, max_batch_size = 2)

    def submit(text: str, max_tokens: int) -> None:
        prompt = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content":text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        request_id = scheduler.add_request(prompt, max_tokens)
        print(f"sumbitted request={request_id}")

    submit("介绍一下巴黎。", max_tokens=8)
    submit("法国的首都是哪里", max_tokens=1)

    round_number = 0
    while scheduler.has_pending_requests():
        round_number += 1
        outputs = scheduler.step() # 每次只让每条活跃请求生成一个 token!!
        print(f"round={round_number} requests={[output.request_id for output in outputs]}")
        for output in outputs:
            print(
                f"  request={output.request_id} input_tokens={output.input_tokens} "
                f"token_id={output.token_id}"
            )
            if output.completion_token_ids is not None:
                text = llm.tokenizer.decode(output.completion_token_ids, skip_special_tokens=True)
                print(f"  finished request={output.request_id} text={text!r}")

        if round_number == 1: # 只在第一轮结束后提交一次。去掉之后每轮结束都会再提交一条新请求，循环就会一直有请求可处理
            submit("日本的首都是哪里？只回答城市名。", max_tokens=4)
    
if __name__ == "__main__":
    main()
