from __future__ import annotations

import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .datasets import DataConfig, get_dataloaders
from .models import ModelConfig, build_model, count_parameters
from .training import TrainConfig, train_model
from .visualization import ExperimentResult, plot_curves, save_history, write_report


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_experiment_configs() -> list[ModelConfig]:
    return [
        ModelConfig(
            name="cnn_baseline",
            label="CNN 基线",
            architecture="cnn",
            kwargs={
                "dropout_prob": 0.0,
                "use_residual": False,
                "use_batchnorm": False,
            },
        ),
        ModelConfig(
            name="cnn_dropout",
            label="CNN + Dropout",
            architecture="cnn",
            kwargs={
                "dropout_prob": 0.3,
                "use_residual": False,
                "use_batchnorm": False,
            },
        ),
        ModelConfig(
            name="cnn_residual",
            label="CNN + Dropout + Residual",
            architecture="cnn",
            kwargs={
                "dropout_prob": 0.3,
                "use_residual": True,
                "use_batchnorm": False,
            },
        ),
        ModelConfig(
            name="cnn_full",
            label="CNN + Dropout + Residual + BatchNorm",
            architecture="cnn",
            kwargs={
                "dropout_prob": 0.3,
                "use_residual": True,
                "use_batchnorm": True,
            },
        ),
        ModelConfig(
            name="rnn_baseline",
            label="RNN 基线",
            architecture="rnn",
            kwargs={
                "hidden_size": 128,
                "num_layers": 1,
                "dropout_prob": 0.0,
                "use_layernorm": False,
                "use_residual": False,
            },
        ),
        ModelConfig(
            name="rnn_improved",
            label="RNN + Dropout + LayerNorm + Residual",
            architecture="rnn",
            kwargs={
                "hidden_size": 128,
                "num_layers": 2,
                "dropout_prob": 0.3,
                "use_layernorm": True,
                "use_residual": True,
            },
        ),
    ]


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "outputs"
    report_path = project_root / "report" / "report.md"

    data_config = DataConfig()
    train_config = TrainConfig(device="cuda" if torch.cuda.is_available() else "cpu")

    set_seed(data_config.seed)

    print("准备数据集...")
    train_loader, test_loader = get_dataloaders(data_config)
    print(
        f"训练样本: {len(train_loader.dataset)} | 测试样本: {len(test_loader.dataset)} | "
        f"批大小: {data_config.batch_size}"
    )

    results: list[ExperimentResult] = []

    for model_config in build_experiment_configs():
        print(f"\n==== 训练 {model_config.label} ====")
        model = build_model(model_config)
        param_count = count_parameters(model)
        print(f"参数量: {param_count / 1e6:.3f} M")

        start_time = perf_counter()
        history = train_model(model, train_loader, test_loader, train_config)
        total_time = perf_counter() - start_time

        experiment_result = ExperimentResult(
            name=model_config.name,
            label=model_config.label,
            architecture=model_config.architecture,
            history=history,
            parameter_count=param_count,
            training_time=total_time,
        )
        results.append(experiment_result)
        save_history(experiment_result, output_dir)

    figure_paths = plot_curves(results, output_dir)

    dataset_desc = (
        f"MNIST，训练子集 {len(train_loader.dataset)} 张，测试子集 {len(test_loader.dataset)} 张，"
        "灰度归一化"
    )
    train_desc = (
        f"epochs={train_config.epochs}, batch_size={data_config.batch_size}, "
        f"lr={train_config.learning_rate}, weight_decay={train_config.weight_decay}"
    )

    write_report(
        results,
        report_path,
        figure_paths,
        dataset_desc=dataset_desc,
        train_desc=train_desc,
    )

    print("\n实验完成，报告已生成：", report_path)


if __name__ == "__main__":
    main()
