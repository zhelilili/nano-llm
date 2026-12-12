import argparse

from nanovllm.llm import LLM
from tokenizers.decoders import DecodeStream

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    llm = LLM("~/huggingface/Qwen3-0.6B", device=args.device)
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "法国的首都是哪里？先回答城市名称，再介绍这个城市。"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # sequence = llm.create_sequence(prompt, max_tokens=8)
    # while not sequence.is_finished:
    #     token_id = llm.step(sequence)
    #     print(f"token_id={token_id}")

    # print(llm.tokenizer.decode(sequence.completion_token_ids, skip_special_tokens=True))

    #逐token打印
    """
    DecodeStream 每次只交出新解码的文本。如果一个字符被拆进多个 token，它会等字符完整再输出。end="" 让文本连续显示，flush=True 让终端立即刷新
    """
    sequence = llm.create_sequence(prompt, max_tokens=8)
    tokenizer = llm.tokenizer.backend_tokenizer
    decoder = DecodeStream(skip_special_tokens=True)

    while True:
        token_id = llm.step(sequence)
        if token_id is None:
            break

        chunk = decoder.step(tokenizer, token_id)
        if chunk:
            print(chunk, end="", flush=True)

    print()


if __name__ == "__main__":
    main()
