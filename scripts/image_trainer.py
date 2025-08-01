#!/usr/bin/env python3
"""
Standalone script for image model training (SDXL or Flux)
"""

import argparse
import asyncio
import os
import subprocess
import sys
import toml

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import core.constants as cst
import trainer.constants as train_cst
import trainer.utils.training_paths as train_paths
from core.config.config_handler import save_config_toml
from core.dataset.prepare_diffusion_dataset import prepare_dataset
from core.models.utility_models import ImageModelType


def get_model_path(path: str) -> str:
    if os.path.isdir(path):
        files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        if len(files) == 1 and files[0].endswith(".safetensors"):
            return os.path.join(path, files[0])
    return path


def count_images_in_dataset(dataset_path: str) -> int:
    """Count number of images in dataset to calculate repeats"""
    count = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                count += 1
    return count


def create_config(task_id, model, model_type, expected_repo_name, hours_to_complete):
    """Create the diffusion config file"""
    
    # Base config for FLUX
    if model_type.lower() == "flux":
        config = {
            "ae": "/app/flux/ae.safetensors",
            "apply_t5_attn_mask": True,
            "bucket_no_upscale": True,
            "bucket_reso_steps": 64,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "caption_extension": ".txt",
            "clip_l": "/app/flux/clip_l.safetensors",
            "discrete_flow_shift": 3.1582,
            "dynamo_backend": "no",
            "epoch": 100,
            "full_bf16": True,
            "gradient_accumulation_steps": 2,
            "gradient_checkpointing": True,
            "guidance_scale": 1.0,
            "highvram": True,
            "huber_c": 0.1,
            "huber_scale": 1,
            "huber_schedule": "snr",
            "huggingface_path_in_repo": "checkpoint",
            "huggingface_repo_id": "",
            "huggingface_repo_type": "model",
            "huggingface_repo_visibility": "public",
            "huggingface_token": "",
            "loss_type": "l2",
            "lr_scheduler": "cosine",
            "lr_scheduler_args": [],
            "lr_scheduler_num_cycles": 1,
            "lr_scheduler_power": 1,
            "max_bucket_reso": 2048,
            "max_data_loader_n_workers": 4,
            "max_timestep": 1000,
            "max_train_steps": 4500,
            "mem_eff_save": True,
            "min_bucket_reso": 256,
            "mixed_precision": "bf16",
            "model_prediction_type": "raw",
            "network_alpha": 128,
            "network_args": ["train_double_block_indices=all", "train_single_block_indices=all", "train_t5xxl=True"],
            "network_dim": 256,
            "network_module": "networks.lora_flux",
            "noise_offset_type": "Original",
            "optimizer_args": ["scale_parameter=False", "relative_step=False", "warmup_init=False", "weight_decay=0.01"],
            "optimizer_type": "Adafactor",
            "output_dir": "/app/outputs",
            "output_name": "last",
            "pretrained_model_name_or_path": "/app/flux/unet.safetensors",
            "prior_loss_weight": 1,
            "resolution": "1024,1024",
            "sample_prompts": "",
            "sample_sampler": "euler_a",
            "save_every_n_epochs": 25,
            "save_model_as": "safetensors",
            "save_precision": "float",
            "seed": 1,
            "t5xxl": "/app/flux/t5xxl_fp16.safetensors",
            "t5xxl_max_token_length": 512,
            "text_encoder_lr": [5e-5, 5e-5],
            "timestep_sampling": "sigmoid",
            "train_batch_size": 2,
            "train_data_dir": "",
            "unet_lr": 1e-4,
            "vae_batch_size": 4,
            "wandb_run_name": "last",
            "xformers": True,
            "max_grad_norm": 1.0,
            "warmup_steps": 500,
            "learning_rate": 1e-4
        }
    else:  # SDXL
        config = {
            "bucket_no_upscale": True,
            "bucket_reso_steps": 64,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "caption_extension": ".txt",
            "clip_skip": 1,
            "epoch": 100,
            "enable_bucket": True,
            "gradient_accumulation_steps": 2,
            "gradient_checkpointing": True,
            "huggingface_path_in_repo": "checkpoint",
            "huggingface_repo_id": "",
            "huggingface_repo_type": "model",
            "huggingface_repo_visibility": "public",
            "huggingface_token": "",
            "keep_tokens": 0,
            "learning_rate": 8e-5,
            "logging_dir": "/app/outputs/logs",
            "lr_scheduler": "cosine",
            "lr_scheduler_num_cycles": 1,
            "lr_warmup_steps": 300,
            "max_bucket_reso": 2048,
            "max_data_loader_n_workers": 8,
            "max_token_length": 150,
            "max_train_steps": 3500,
            "min_bucket_reso": 256,
            "mixed_precision": "bf16",
            "network_alpha": 128,
            "network_args": [],
            "network_dim": 256,
            "network_module": "networks.lora",
            "noise_offset": 0.0,
            "optimizer_args": ["weight_decay=0.01", "betas=[0.9,0.999]"],
            "optimizer_type": "AdamW8bit",
            "output_dir": "/app/outputs",
            "output_name": "last",
            "pretrained_model_name_or_path": "",
            "prior_loss_weight": 1.0,
            "resolution": "1024,1024",
            "resume": "",
            "sample_every_n_epochs": 10,
            "sample_prompts": "",
            "sample_sampler": "euler_a",
            "save_every_n_epochs": 25,
            "save_model_as": "safetensors",
            "save_precision": "float",
            "seed": 42,
            "shuffle_caption": False,
            "text_encoder_lr": 5e-5,
            "train_batch_size": 4,
            "train_data_dir": "",
            "train_text_encoder": False,
            "unet_lr": 8e-5,
            "vae_batch_size": 8,
            "v_parameterization": False,
            "v_pred_like_loss": 0,
            "wandb_api_key": "",
            "xformers": True,
            "min_snr_gamma": 5,
            "max_grad_norm": 1.0
        }
    
    # Update paths
    config["pretrained_model_name_or_path"] = model
    config["train_data_dir"] = train_paths.get_image_training_images_dir(task_id)
    output_dir = train_paths.get_checkpoints_output_path(task_id, expected_repo_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    config["output_dir"] = output_dir
    
    # Adjust training time
    if hours_to_complete < 2:
        config["max_train_steps"] = min(config.get("max_train_steps", 3500), 2000)
        config["save_every_n_epochs"] = 50
    elif hours_to_complete < 4:
        config["max_train_steps"] = min(config.get("max_train_steps", 3500), 3000)
    
    print(f"Config created for {model_type.upper()}", flush=True)
    print(f"Network dim: {config.get('network_dim')}, Alpha: {config.get('network_alpha')}", flush=True)
    print(f"Max train steps: {config.get('max_train_steps')}", flush=True)

    # Save config
    config_path = os.path.join(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, f"{task_id}.toml")
    save_config_toml(config, config_path)
    print(f"Created config at {config_path}", flush=True)
    return config_path


def run_training(model_type, config_path):
    print(f"Starting training with config: {config_path}", flush=True)

    training_command = [
        "accelerate", "launch",
        "--dynamo_backend", "no",
        "--dynamo_mode", "default",
        "--mixed_precision", "bf16",
        "--num_processes", "1",
        "--num_machines", "1",
        "--num_cpu_threads_per_process", "2",
        f"/app/sd-scripts/{model_type}_train_network.py",
        "--config_file", config_path
    ]

    try:
        print("Starting training subprocess...\n", flush=True)
        process = subprocess.Popen(
            training_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="", flush=True)

        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, training_command)

        print("Training subprocess completed successfully.", flush=True)

    except subprocess.CalledProcessError as e:
        print("Training subprocess failed!", flush=True)
        print(f"Exit Code: {e.returncode}", flush=True)
        print(f"Command: {' '.join(e.cmd) if isinstance(e.cmd, list) else e.cmd}", flush=True)
        raise RuntimeError(f"Training subprocess failed with exit code {e.returncode}")


async def main():
    print("---STARTING IMAGE TRAINING SCRIPT (H200 Optimized)---", flush=True)
    
    parser = argparse.ArgumentParser(description="Image Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--dataset-zip", required=True, help="Link to dataset zip file")
    parser.add_argument("--model-type", required=True, choices=["sdxl", "flux"], help="Model type")
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument("--hours-to-complete", type=float, required=True, help="Number of hours to complete the task")
    args = parser.parse_args()

    os.makedirs(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, exist_ok=True)
    os.makedirs(train_cst.IMAGE_CONTAINER_IMAGES_PATH, exist_ok=True)

    model_path = train_paths.get_image_base_model_path(args.model)

    # Create config
    config_path = create_config(
        args.task_id,
        model_path,
        args.model_type,
        args.expected_repo_name,
        args.hours_to_complete,
    )

    # Prepare dataset
    print("Preparing dataset...", flush=True)
    
    # Calculate repeats based on dataset size
    dataset_zip_path = train_paths.get_image_training_zip_save_path(args.task_id)
    temp_extract_path = f"/tmp/dataset_count_{args.task_id}"
    
    # Extract to count images
    os.makedirs(temp_extract_path, exist_ok=True)
    subprocess.run(["unzip", "-q", dataset_zip_path, "-d", temp_extract_path], check=True)
    
    image_count = count_images_in_dataset(temp_extract_path)
    print(f"Found {image_count} images in dataset", flush=True)
    
    # Calculate repeats (target ~1000 steps minimum)
    if image_count < 10:
        repeats = 20
    elif image_count < 20:
        repeats = 10
    elif image_count < 50:
        repeats = 5
    else:
        repeats = 1 if args.model_type == ImageModelType.FLUX.value else 10
    
    print(f"Using {repeats} repeats for dataset", flush=True)
    
    # Clean temp directory
    subprocess.run(["rm", "-rf", temp_extract_path], check=True)

    prepare_dataset(
        training_images_zip_path=dataset_zip_path,
        training_images_repeat=repeats,
        instance_prompt=cst.DIFFUSION_DEFAULT_INSTANCE_PROMPT,
        class_prompt=cst.DIFFUSION_DEFAULT_CLASS_PROMPT,
        job_id=args.task_id,
        output_dir=train_cst.IMAGE_CONTAINER_IMAGES_PATH
    )

    # Run training
    run_training(args.model_type, config_path)


if __name__ == "__main__":
    asyncio.run(main())
