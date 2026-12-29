from huggingface_hub import hf_hub_download

for i in range(1, 6):
    print(
        hf_hub_download(
            "commaai/comma2k19",
            f"raw_data/Chunk_{i}.zip",
            repo_type="dataset",
            revision="4bff77c7254c654c28d4c2726186b4e825adccee",
        )
    )
