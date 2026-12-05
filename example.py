import argparse

from nanovllm import LLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="~/huggingface/Qwen3-0.6B")
    parser.add_argument("--prompt", default="法国的首都是哪里？只回答城市名称。")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    llm = LLM(args.model, device=args.device)
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    output = llm.generate(prompt, max_tokens=args.max_tokens)
    print(output["text"])


if __name__ == "__main__":
    main()
