import argparse

from nanovllm.llm import LLM
from nanovllm.scheduler import Scheduler



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    llm = LLM("~/huggingface/Qwen3-0.6B", device=args.device, block_size=4, num_blocks=3)
    scheduler = Scheduler(llm, max_batch_size=2)
    scheduler.add_request("The capital of France", max_tokens=4)
    scheduler.add_request("The capital of Japan", max_tokens=4)

    round_number = 0
    while scheduler.has_pending_requests():
        round_number += 1
        outputs = scheduler.step()
        if scheduler.last_preempted_request_ids:
            print(f"round={round_number} preempted={scheduler.last_preempted_request_ids}")

        print(f"round={round_number} free_blocks={llm.block_manager.num_free_blocks}")
        for output in outputs:
            print(
                f"  request={output.request_id} input_tokens={output.input_tokens} "
                f"token_id={output.token_id}"
            )
            if output.completion_token_ids is not None:
                text = llm.tokenizer.decode(output.completion_token_ids, skip_special_tokens=True)
                print(f"  finished request={output.request_id} text={text!r}")

        running_blocks = {
            request_id: sequence.block_table for request_id, sequence in scheduler.running.items()
        }
        print(f"  running_blocks={running_blocks}")


if __name__ == "__main__":
    main()
