import inspect
from typing import get_args, get_origin, Literal, Union
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import matplotlib.pyplot as plt


def scheduler_wrapper(scheduler_name, lr, steps, model=None, optimizer=None, **kwargs):
    if model is None:
        model = nn.Linear(1, 1)  # fresh model each time
    if optimizer is None:
        optimizer = optim.SGD(model.parameters(), lr=lr)

    # Get the scheduler class
    try:
        SchedulerClass = getattr(lr_scheduler, scheduler_name)
    except AttributeError:
        raise ValueError(f"Scheduler '{scheduler_name}' not found in torch.optim.lr_scheduler.")

    # Auto-inject common scheduler arguments if relevant
    if scheduler_name == 'OneCycleLR':
        kwargs.setdefault('max_lr', lr)
        kwargs.setdefault('total_steps', steps)
    elif scheduler_name == 'CosineAnnealingLR':
        kwargs.setdefault('T_max', steps)
    elif scheduler_name == 'PolynomialLR':
        kwargs.setdefault('total_iters', steps)
    elif scheduler_name == 'CyclicLR':
        kwargs.setdefault('max_lr', lr)
        kwargs.setdefault('base_lr', lr/10)

    # Get accepted argument names from the scheduler constructor
    sig = inspect.signature(SchedulerClass.__init__)
    accepted_kwargs = {
        k: v for k, v in kwargs.items() if k in sig.parameters
    }

    # Create scheduler with filtered kwargs
    scheduler = SchedulerClass(optimizer, **accepted_kwargs)
    return optimizer, scheduler


def extract_numeric_and_string_params(scheduler_class_or_name):
    if isinstance(scheduler_class_or_name, str):
        # Get the scheduler class
        try:
            scheduler_class = getattr(lr_scheduler, scheduler_class_or_name)
        except AttributeError:
            raise ValueError(f"Scheduler '{scheduler_class_or_name}' not found in torch.optim.lr_scheduler.")
    else:
        scheduler_class = scheduler_class_or_name

    sig = inspect.signature(scheduler_class.__init__)
    extracted = {}

    for name, param in sig.parameters.items():
        if name in ['self', 'optimizer']:  # skip internal
            continue

        annotation = param.annotation
        default = param.default if param.default is not inspect.Parameter.empty else None

        type_info = None
        choices = None

        origin = get_origin(annotation)
        args = get_args(annotation)

        if annotation in [int, float, str]:
            type_info = annotation.__name__
        elif origin == Union:
            # Try to find the simplest usable type
            simple_types = [a.__name__ for a in args if a in [int, float, str]]
            if simple_types:
                type_info = simple_types[0]
        elif origin == Literal:
            type_info = "str"
            choices = list(args)
        elif origin in [int, float, str]:
            type_info = origin.__name__

        if type_info:
            extracted[name] = {
                "type": type_info,
                "default": default,
                "choices": choices
            }

    return extracted


def iterate_scheduler(optimizer, scheduler, steps):
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    return lrs


def plot_lrs(lrs, title=None):
    """lrs: list of dictionaries with 'name' and 'lrs' keys"""
    if title is None:
        title = "Learning Rate Scheduler Comparison"
    fig, ax = plt.subplots(figsize=(10, 6))
    for lr_info in lrs:
        name = lr_info['name']
        lrs = lr_info['lrs']
        ax.plot(range(len(lrs)), lrs, label=name)
    ax.set_xlabel('Step')
    ax.set_ylabel('Learning Rate')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig
