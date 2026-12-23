
import time
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"


def main():
    torch.set_num_threads(2)

    print("Loading NLI tokenizer and model...")

    start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
        trust_remote_code=False,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
    )

    model = model.to("cpu")
    model.eval()

    load_time = time.perf_counter() - start

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print(f"\nModel loading time: {load_time:.3f} seconds")
    print(f"Total parameters: {parameters:,}")
    print(f"Parameter memory: {parameter_bytes / 1024**2:.2f} MiB")
    print("Device:", next(model.parameters()).device)
    print("Label mapping:", model.config.id2label)
    print("Tokenizer max length:", tokenizer.model_max_length)

    test_cases = [
        (
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 25 MB.",
            "entailment",
        ),
        (
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 50 MB.",
            "contradiction",
        ),
        (
            "Users must authenticate before uploading files.",
            "The system supports Excel files.",
            "neutral",
        ),
        (
            "All uploaded documents are encrypted.",
            "Uploaded documents are not encrypted.",
            "contradiction",
        ),
        (
            "The system accepts PDF documents.",
            "PDF documents can be uploaded.",
            "entailment",
        ),
        (
            "The application uses PostgreSQL.",
            "The application is deployed on AWS.",
            "neutral",
        ),
    ]

    correct = 0
    latencies = []

    for index, (premise, hypothesis, expected) in enumerate(
        test_cases, start=1
    ):

        start = time.perf_counter()

        inputs = tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=False,
        )

        token_count = inputs["input_ids"].shape[1]

        if token_count > 512:
            raise ValueError("NLI input exceeds token limit.")

        with torch.inference_mode():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1,
            )[0]

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

        scores = {
            model.config.id2label[i]: float(probabilities[i])
            for i in range(len(probabilities))
        }

        predicted = max(scores, key=scores.get)

        passed = predicted == expected

        correct += int(passed)

        print("\n" + "=" * 60)
        print("Test:", index)
        print("Premise:", premise)
        print("Hypothesis:", hypothesis)
        print("Expected:", expected)
        print("Predicted:", predicted)

        for label, probability in scores.items():
            print(f"{label}: {probability:.6f}")

        print("Probability sum:", sum(scores.values()))
        print("Input tokens:", token_count)
        print(f"Inference time: {elapsed:.2f} ms")
        print("Result:", "PASS" if passed else "FAIL")

    print("\n" + "=" * 60)
    print("NLI MODEL SMOKE TEST SUMMARY")
    print("=" * 60)

    print(f"Correct predictions: {correct}/{len(test_cases)}")

    print(
        f"Smoke test accuracy: "
        f"{correct / len(test_cases) * 100:.2f}%"
    )

    print(
        f"Mean inference latency: "
        f"{sum(latencies) / len(latencies):.2f} ms"
    )

    return 0 if correct == len(test_cases) else 1


if __name__ == '__main__':
    raise SystemExit(main())
