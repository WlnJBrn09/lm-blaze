"""Collect offline bandit rollouts from a toy browser menu, plus unrelated controls."""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MENUS = [
    ("browser", "Reopen the previous page", ["Back", "Forward", "Reload"], 0),
    ("browser", "Update the contents of the page", ["New tab", "Reload", "Back"], 1),
    ("browser", "Save this page for later", ["Print", "Zoom", "Bookmark"], 2),
    ("browser", "Look for a word on this page", ["Find", "Forward", "Help"], 0),
    ("browser", "Make text larger", ["Zoom out", "Zoom in", "Reload"], 1),
    ("browser", "Visit a link separately", ["Copy", "Close", "Open in new tab"], 2),
    ("reference", "Pick a fruit", ["Wheat", "Rice", "Apple"], 2),
    ("reference", "Pick a direction", ["West", "Lake", "Cloud"], 0),
    ("reference", "Pick a prime number", ["Four", "Five", "Six"], 1),
    ("reference", "Pick a color", ["Blue", "Loud", "High"], 0),
]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument(
        "--evaluate", metavar="ADAPTER", help="compare PEFT adapter to the base policy"
    )
    args = parser.parse_args()
    torch.manual_seed(12)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, use_safetensors=True
    )
    model.eval()
    labels = ["A", "B", "C"]
    encoded = [tokenizer.encode(" " + label, add_special_tokens=False) for label in labels]
    if any(len(x) != 1 for x in encoded):
        raise ValueError("choose single-token action labels for this tokenizer")
    choices = [x[0] for x in encoded]
    if args.evaluate:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.evaluate).eval()
    results = {"browser": [], "reference": []}
    for domain, goal, actions, correct in MENUS:
        prompt = goal + ".\n" + "".join(f"{k}. {v}\n" for k, v in zip(labels, actions)) + "Answer:"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1, choices]
        logp = logits.log_softmax(-1)
        prob = logp.exp()
        if args.evaluate:
            with model.disable_adapter():
                base = (
                    model(torch.tensor([ids]), use_cache=False).logits[0, -1, choices].softmax(-1)
                )
            results[domain].append([base[correct].item(), prob[correct].item()])
            continue
        # Reward is 1 for the correct action. E[reward] is an exact state baseline.
        for action in torch.multinomial(prob, args.samples, replacement=True).tolist():
            print(
                json.dumps(
                    {
                        "domain": domain,
                        "prompt": ids,
                        "completion": [choices[action]],
                        "allowed_ids": choices,
                        "old_logp": [logp[action].item()],
                        "advantage": float(action == correct) - prob[correct].item(),
                    }
                )
            )

    if args.evaluate:
        for key, values in results.items():
            before, after = torch.tensor(values).mean(0).tolist()
            print(f"{key} mean probability of correct choice  {before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    main()
