import os
import sys
import json
import glob
import argparse
import traceback

sys.path.insert(0, os.path.abspath("MFLM"))
import cli_demo


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dte-fdm-dir",
        default="./webwarriors/experiments/phase2/results/dte_fdm"
    )

    parser.add_argument(
        "--mflm-output",
        default="./webwarriors/experiments/phase2/results/mflm"
    )

    parser.add_argument(
        "--version",
        default="./weight/fakeshield-v1-22b/MFLM"
    )

    parser.add_argument(
        "--precision",
        default="bf16"
    )

    parser.add_argument(
        "--image_size",
        default=1024,
        type=int
    )

    parser.add_argument(
        "--model_max_length",
        default=1536,
        type=int
    )

    parser.add_argument(
        "--vision-tower",
        default="./clip-vit-large-patch14-336"
    )

    parser.add_argument(
        "--local-rank",
        default=0,
        type=int
    )

    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        choices=["llava_v1", "llava_llama_2"]
    )

    parser.add_argument(
        "--batch-limit",
        default=10,
        type=int
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Load DTE-FDM records
    # ---------------------------------------------------------

    dte_files = sorted(
        glob.glob(
            os.path.join(
                args.dte_fdm_dir,
                "*.json"
            )
        )
    )

    print("======== MFLM 10-IMAGE BATCH SETUP ========")
    print("DTE-FDM JSON files found:", len(dte_files))
    print("Maximum new inference attempts:", args.batch_limit)

    if len(dte_files) == 0:
        print("No DTE-FDM JSON files found.")
        return

    records = []

    for path in dte_files:
        with open(path, "r", encoding="utf-8") as f:
            record = json.load(f)

        records.append(record)

    print("DTE-FDM records loaded:", len(records))

    os.makedirs(
        args.mflm_output,
        exist_ok=True
    )

    # ---------------------------------------------------------
    # MFLM arguments
    # ---------------------------------------------------------

    mflm_args = argparse.Namespace(
        version=args.version,
        precision=args.precision,
        image_size=args.image_size,
        model_max_length=args.model_max_length,
        vision_tower=args.vision_tower,
        local_rank=args.local_rank,
        use_mm_start_end=True,
        conv_type=args.conv_type,
    )

    # ---------------------------------------------------------
    # Load MFLM ONCE
    # ---------------------------------------------------------

    print()
    print("======== MFLM MODEL LOADING ========")

    tokenizer = cli_demo.setup_tokenizer_and_special_tokens(
        mflm_args
    )

    model = cli_demo.initialize_model(
        mflm_args,
        tokenizer
    )

    model = cli_demo.prepare_model_for_inference(
        model,
        mflm_args
    )

    global_enc_processor = (
        cli_demo.CLIPImageProcessor.from_pretrained(
            model.config.vision_tower
        )
    )

    transform = cli_demo.ResizeLongestSide(
        mflm_args.image_size
    )

    model.eval()

    print("======== MFLM MODEL LOADED ========")

    # ---------------------------------------------------------
    # Set cli_demo globals
    # ---------------------------------------------------------

    cli_demo.args = mflm_args
    cli_demo.tokenizer = tokenizer
    cli_demo.model = model
    cli_demo.global_enc_processor = global_enc_processor
    cli_demo.transform = transform

    cli_demo.conv_history = {
        "user": [],
        "model": []
    }

    cli_demo.mask_path = None

    # ---------------------------------------------------------
    # PROCESS BATCH
    # ---------------------------------------------------------

    print()
    print("======== MFLM LOCALIZATION BEGIN ========")

    completed = 0
    skipped = 0
    failed = 0
    attempted = 0

    for index, record in enumerate(records, 1):

        # -----------------------------------------------------
        # Stop after 10 NEW inference attempts
        # -----------------------------------------------------

        if attempted >= args.batch_limit:
            print()
            print(
                f"Reached batch limit of "
                f"{args.batch_limit} inference attempts."
            )
            print(
                "Stopping this process so the next run "
                "starts with a fresh MFLM model."
            )
            break

        input_image = record.get(
            "image",
            ""
        )

        input_text = record.get(
            "outputs",
            ""
        )

        filename = os.path.basename(
            input_image
        )

        output_path = os.path.join(
            args.mflm_output,
            filename
        )

        # -----------------------------------------------------
        # Already processed
        # -----------------------------------------------------

        if os.path.exists(output_path):

            print(
                f"[{index}/{len(records)}] "
                f"SKIP {filename} "
                f"(already exists)"
            )

            skipped += 1
            continue

        # -----------------------------------------------------
        # DTE-FDM says not manipulated
        # -----------------------------------------------------

        if "has not been tampered with" in input_text:

            print(
                f"[{index}/{len(records)}] "
                f"SKIP {filename} "
                f"(DTE-FDM: not tampered)"
            )

            skipped += 1
            continue

        # -----------------------------------------------------
        # This is a NEW inference attempt
        # -----------------------------------------------------

        attempted += 1

        print()
        print(
            f"[{index}/{len(records)}] "
            f"Processing {filename} "
            f"(attempt {attempted}/{args.batch_limit})"
        )

        try:

            # Reset conversation state
            cli_demo.conv_history = {
                "user": [],
                "model": []
            }

            cli_demo.conv = None

            # -------------------------------------------------
            # Existing MFLM inference
            # -------------------------------------------------

            output_image, markdown_out = cli_demo.inference(
                input_text,
                {
                    "image": input_image,
                    "boxes": []
                },
                False,
                False
            )

            # -------------------------------------------------
            # Save predicted mask
            # -------------------------------------------------

            if output_image is None:

                print(
                    f"    WARNING: no mask generated "
                    f"for {filename}"
                )

                failed += 1
                continue

            output_image.save(
                output_path
            )

            print(
                f"    Mask saved: {output_path}"
            )

            completed += 1

        except Exception as e:

            failed += 1

            print(
                f"    ERROR processing {filename}: "
                f"{type(e).__name__}: {e}"
            )

            traceback.print_exc()

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------

    print()
    print("======== MFLM 10-IMAGE BATCH COMPLETE ========")
    print("Total DTE-FDM records:", len(records))
    print("New inference attempts:", attempted)
    print("Masks generated:", completed)
    print("Skipped:", skipped)
    print("Failed:", failed)
    print("Output directory:", args.mflm_output)
    print()
    print(
        "Process exiting now. "
        "Next run will load a completely fresh MFLM model."
    )


if __name__ == "__main__":
    main()
