#!/usr/bin/env python3
"""
Standalone script for text model training (Instruct, DPO, GRPO)
Optimized for H200 GPU
"""

import argparse
import asyncio
import json
import os
import pathlib
import shutil
import subprocess
import sys
import yaml

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import trainer.constants as train_cst
import trainer.utils.training_paths as train_paths
from core.models.utility_models import DpoDatasetType, GrpoDatasetType, InstructTextDatasetType


def get_model_size(model_name: str) -> int:
    model_name_lower = model_name.lower()
    
    size_patterns = {
        "70b": 70_000_000_000,
        "65b": 65_000_000_000,
        "40b": 40_000_000_000,
        "34b": 34_000_000_000,
        "30b": 30_000_000_000,
        "20b": 20_000_000_000,
        "13b": 13_000_000_000,
        "12b": 12_000_000_000,
        "11b": 11_000_000_000,
        "10b": 10_000_000_000,
        "9b": 9_000_000_000,
        "8b": 8_000_000_000,
        "7b": 7_000_000_000,
        "6b": 6_000_000_000,
        "3b": 3_000_000_000,
        "2b": 2_000_000_000,
        "1b": 1_000_000_000,
        "1.5b": 1_500_000_000,
        "1.1b": 1_100_000_000,
        "0.5b": 500_000_000,
        "350m": 350_000_000,
        "125m": 125_000_000,
    }
    
    for pattern, size in size_patterns.items():
        if pattern in model_name_lower:
            return size
    
    if "llama-3" in model_name_lower or "llama3" in model_name_lower:
        return 8_000_000_000
    elif "qwen2" in model_name_lower:
        return 7_000_000_000
    elif "mistral" in model_name_lower:
        return 7_000_000_000
    elif "gemma" in model_name_lower:
        if "2b" in model_name_lower:
            return 2_000_000_000
        elif "9b" in model_name_lower:
            return 9_000_000_000
        return 7_000_000_000
    
    return 7_000_000_000


def create_config(task_id, model, dataset, dataset_type, file_format, output_dir, expected_repo_name=None, task_type=None):
    """Create optimized config for H200"""
    
    # Base config
    config = {
        "base_model": model,
        "model_type": "AutoModelForCausalLM",
        "tokenizer_type": "AutoTokenizer",
        "trust_remote_code": True,
        "bf16": True,
        "fp16": False,
        "load_in_8bit": False,
        "load_in_4bit": False,
        "adapter": "lora",
        "lora_model_dir": None,
        "lora_target_modules": ["all-linear"],
        "lora_target_linear": True,
        "lora_dropout": 0.05,
        "wandb_project": "Gradients-On-Demand",
        "wandb_mode": "offline",
        "output_dir": output_dir,
        "hub_model_id": f"rayonlabs/{expected_repo_name or task_id}",
        "dataset_processes": 8,
        "group_by_length": False,
        "model_kwargs": {"attn_implementation": "flash_attention_2"},
        "pad_to_sequence_len": True,
        "ddp_timeout": 1800,
        "ddp_bucket_cap_mb": 25,
        "fsdp": [],
        "fsdp_config": {},
        "deepspeed": None,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "strict": False,
        "batch_size": 1,
        "hub_strategy": "checkpoint",
        "push_to_hub": True,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
        "torch_compile": False,
        "tf32": True,
        "wandb_runid": task_id,
        "wandb_name": task_id,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_total_limit": 5,
    }
    
    # Dataset configuration
    dataset_entry = {
        "path": "/workspace/input_data/",
        "ds_type": "json",
        "data_files": [os.path.basename(dataset)]
    }
    
    if isinstance(dataset_type, InstructTextDatasetType):
        if dataset_type.field_output:
            dataset_entry["type"] = {
                "format": "custom",
                "field_instruction": dataset_type.field_instruction,
                "field_output": dataset_type.field_output,
                "field_input": dataset_type.field_input,
                "field_system": dataset_type.field_system,
                "no_input_format": "{instruction}",
                "format": "{instruction} {input}" if dataset_type.field_input else "{instruction}"
            }
        else:
            dataset_entry["type"] = "completion"
            dataset_entry["field"] = dataset_type.field_instruction
    
    elif isinstance(dataset_type, DpoDatasetType):
        dataset_entry["type"] = "chatml.default"
        dataset_entry["split"] = "train"
        config["rl"] = "dpo"
        
    elif isinstance(dataset_type, GrpoDatasetType):
        dataset_entry["split"] = "train"
        # GRPO specific TRL config
        config["trl"] = {
            "num_ppo_epochs": 4,
            "chunk_size": 128,
            "log_with": "wandb",
            "tracker_kwargs": {"wandb": {"project": "Gradients-On-Demand"}},
            "log_stats": True,
            "reward_funcs": [],
            "reward_weights": []
        }
    
    config["datasets"] = [dataset_entry]
    
    # Model size detection and optimization
    model_size = get_model_size(model)
    
    print(f"Configuring for model: {model}", flush=True)
    print(f"Detected model size: {model_size/1e9:.1f}B", flush=True)
    print(f"Task type: {task_type}", flush=True)
    
    # Apply H200 optimizations based on model size
    if model_size < 3_000_000_000:
        config["micro_batch_size"] = 32
        config["gradient_accumulation_steps"] = 2
        config["sequence_len"] = 4096
        config["gradient_checkpointing"] = False
        config["lora_r"] = 64
        config["lora_alpha"] = 128
        config["learning_rate"] = 5e-4
        base_steps = 2000
        save_steps = 100
        
    elif model_size < 13_000_000_000:
        config["micro_batch_size"] = 8
        config["gradient_accumulation_steps"] = 4
        config["sequence_len"] = 4096
        config["gradient_checkpointing"] = True
        config["lora_r"] = 128
        config["lora_alpha"] = 256
        config["learning_rate"] = 2e-4
        base_steps = 1500
        save_steps = 75
        
    elif model_size < 70_000_000_000:
        config["micro_batch_size"] = 2
        config["gradient_accumulation_steps"] = 8
        config["sequence_len"] = 4096
        config["gradient_checkpointing"] = True
        config["lora_r"] = 256
        config["lora_alpha"] = 512
        config["learning_rate"] = 1e-4
        base_steps = 1000
        save_steps = 50
        
    else:
        config["micro_batch_size"] = 1
        config["gradient_accumulation_steps"] = 16
        config["sequence_len"] = 2048
        config["gradient_checkpointing"] = True
        config["lora_r"] = 256
        config["lora_alpha"] = 512
        config["learning_rate"] = 5e-5
        base_steps = 500
        save_steps = 25
    
    config["max_steps"] = base_steps
    config["warmup_steps"] = max(50, base_steps // 10)
    config["save_steps"] = save_steps
    config["lr_scheduler"] = "constant_with_warmup"
    
    # Task-specific adjustments
    if task_type == "DPOTASK":
        config["learning_rate"] = config["learning_rate"] * 0.1
        config["max_steps"] = int(config["max_steps"] * 0.8)
        config["evaluation_strategy"] = "no"
        config["val_set_size"] = 0
        
    elif task_type == "GRPOTASK":
        if "trl" in config:
            config["trl"]["num_generations"] = 8
            config["trl"]["max_completion_length"] = 512 if model_size < 13_000_000_000 else 256
            config["trl"]["mini_batch_size"] = config["micro_batch_size"]
            config["trl"]["batch_size_per_gpu"] = config["micro_batch_size"]
        config["learning_rate"] = 2e-6
        config["sequence_len"] = 1024
        config["max_steps"] = int(config["max_steps"] * 1.2)
        config["sample_packing"] = False
        config["eval_sample_packing"] = False
        config["flash_attention"] = False
        config["flash_attn_cross_entropy"] = False
        config["flash_attn_rms_norm"] = False
        config["evaluation_strategy"] = "no"
        config["val_set_size"] = 0
    else:
        # InstructText task
        config["evaluation_strategy"] = "no"
        config["val_set_size"] = 0
    
    # Flash attention settings
    if task_type != "GRPOTASK":
        config["flash_attention"] = True
        config["flash_attn_cross_entropy"] = True
        config["flash_attn_rms_norm"] = True
        config["sample_packing"] = True if model_size < 13_000_000_000 else False
    
    # PEFT configuration
    config["base_model_name_or_path"] = model
    config["adapter_config"] = {
        "base_model_name_or_path": model,
        "inference_mode": False,
        "r": config.get("lora_r", 128),
        "lora_alpha": config.get("lora_alpha", 256),
        "lora_dropout": config.get("lora_dropout", 0.05),
        "task_type": "CAUSAL_LM"
    }
    
    total_batch_size = config["micro_batch_size"] * config["gradient_accumulation_steps"]
    
    print(f"Optimized config for model size {model_size/1e9:.1f}B, task {task_type}", flush=True)
    print(f"Batch size: {config['micro_batch_size']}, Grad accum: {config['gradient_accumulation_steps']}", flush=True)
    print(f"Total batch size: {total_batch_size}, LR: {config['learning_rate']}", flush=True)
    print(f"Max steps: {config['max_steps']}, Warmup: {config['warmup_steps']}", flush=True)
    print(f"Save every: {save_steps} steps", flush=True)
    
    # Create wandb directory
    os.makedirs(train_cst.WANDB_LOGS_DIR, exist_ok=True)
    
    return config


def prepare_dataset(dataset_path, task_type, file_format):
    """Prepare dataset for training"""
    data_path, root_path = train_paths.get_axolotl_dataset_paths(os.path.basename(dataset_path))
    
    print(f"Copying dataset to {data_path} and {root_path}", flush=True)
    shutil.copy(dataset_path, data_path)
    shutil.copy(dataset_path, root_path)
    
    return os.path.basename(dataset_path)


def create_reward_funcs_file(reward_funcs, task_id):
    """Create reward functions file for GRPO"""
    filename = f"rewards_{task_id}"
    filepath = os.path.join(train_cst.AXOLOTL_DIRECTORIES["src"], f"{filename}.py")
    
    func_names = []
    with open(filepath, "w") as f:
        f.write("# Auto-generated reward functions file\n\n")
        for reward_func in reward_funcs:
            f.write(f"{reward_func}\n\n")
            if "def " in reward_func:
                func_name = reward_func.split("def ")[1].split("(")[0].strip()
                func_names.append(func_name)
    
    return filename, func_names


def run_training(config_path):
    """Run axolotl training"""
    print(f"Starting training with config: {config_path}", flush=True)
    
    training_command = [
        "accelerate", "launch",
        "-m", "axolotl.cli.train",
        config_path
    ]
    
    try:
        print("Starting training subprocess...\n", flush=True)
        process = subprocess.Popen(
            training_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=train_cst.AXOLOTL_DIRECTORIES["root"]
        )
        
        for line in process.stdout:
            print(line, end="", flush=True)
        
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, training_command)
        
        print("Training completed successfully.", flush=True)
        
    except subprocess.CalledProcessError as e:
        print(f"Training failed with exit code {e.returncode}", flush=True)
        raise RuntimeError(f"Training subprocess failed with exit code {e.returncode}")


def patch_wandb_symlinks(base_dir: str):
    """Fix wandb symlinks for upload"""
    for root, _, files in os.walk(base_dir):
        for name in files:
            full_path = os.path.join(root, name)
            if os.path.islink(full_path):
                target_path = os.readlink(full_path)
                try:
                    os.unlink(full_path)
                    if os.path.exists(target_path):
                        shutil.copy(target_path, full_path)
                    else:
                        pathlib.Path(full_path).touch()
                except Exception as e:
                    print(f"Symlink patch failed: {e}", flush=True)


def patch_model_metadata(output_dir: str, base_model_id: str):
    """Fix model metadata for HuggingFace upload"""
    adapter_config_path = os.path.join(output_dir, "adapter_config.json")
    
    if os.path.exists(adapter_config_path):
        with open(adapter_config_path, "r") as f:
            adapter_config = json.load(f)
        
        adapter_config["base_model_name_or_path"] = base_model_id
        
        with open(adapter_config_path, "w") as f:
            json.dump(adapter_config, f, indent=2)
        
        print(f"Patched adapter_config.json with base model: {base_model_id}", flush=True)


async def main():
    print("---STARTING TEXT TRAINING SCRIPT (H200 Optimized)---", flush=True)
    
    parser = argparse.ArgumentParser(description="Text Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Base model to finetune")
    parser.add_argument("--dataset", required=True, help="S3 dataset URL")
    parser.add_argument("--dataset-type", required=True, help="JSON structure of dataset")
    parser.add_argument("--task-type", required=True, help="InstructTextTask, DpoTask, or GrpoTask")
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument("--hours-to-complete", type=float, required=True, help="Time limit in hours")
    parser.add_argument("--file-format", default="json", help="Dataset file format")
    
    args = parser.parse_args()
    
    # Parse dataset type
    dataset_type_dict = json.loads(args.dataset_type)
    if args.task_type == "InstructTextTask":
        dataset_type = InstructTextDatasetType(**dataset_type_dict)
    elif args.task_type == "DpoTask":
        dataset_type = DpoDatasetType(**dataset_type_dict)
    elif args.task_type == "GrpoTask":
        dataset_type = GrpoDatasetType(**dataset_type_dict)
    else:
        raise ValueError(f"Unknown task type: {args.task_type}")
    
    # Get model path
    model_path = train_paths.get_text_base_model_path(args.model)
    
    # Prepare dataset
    dataset_path = train_paths.get_text_dataset_path(args.task_id)
    dataset_filename = prepare_dataset(dataset_path, args.task_type, args.file_format)
    
    # Get output directory
    output_dir = train_paths.get_checkpoints_output_path(args.task_id, args.expected_repo_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Create optimized config
    config = create_config(
        args.task_id,
        model_path,
        dataset_filename,
        dataset_type,
        args.file_format,
        output_dir,
        args.expected_repo_name,
        args.task_type.upper()
    )
    
    # Handle GRPO reward functions
    if args.task_type == "GrpoTask" and dataset_type.reward_functions:
        filename, func_names = create_reward_funcs_file(
            [rf.reward_func for rf in dataset_type.reward_functions],
            args.task_id
        )
        config["trl"]["reward_funcs"] = [f"axolotl.src.{filename}.{fn}" for fn in func_names]
        config["trl"]["reward_weights"] = [rf.reward_weight for rf in dataset_type.reward_functions]
    
    # Save config
    config_path = os.path.join(train_cst.AXOLOTL_DIRECTORIES["configs"], f"{args.task_id}.yml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    
    print(f"Created config at {config_path}", flush=True)
    
    # Run training
    run_training(config_path)
    
    # Post-processing
    patch_wandb_symlinks(train_cst.WANDB_LOGS_DIR)
    patch_model_metadata(output_dir, args.model)
    
    print("Training completed!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
