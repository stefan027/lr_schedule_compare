from copy import deepcopy
import torch
# torch.classes.__path__ = []  # Temp fix related to https://github.com/streamlit/streamlit/issues/744
import streamlit as st
from lr_schedule_compare import (
    extract_numeric_and_string_params,
    scheduler_wrapper,
    iterate_scheduler,
    plot_lrs
)


SCHEDULERS = [
    # "MultiplicativeLR",
    "StepLR",
    "MultiStepLR",
    "ConstantLR",
    "LinearLR",
    "ExponentialLR",
    "PolynomialLR",
    "CosineAnnealingLR",
    "CyclicLR",
    "OneCycleLR",
    "CosineAnnealingWarmRestarts",
]
DEFAULTS = [
    "LinearLR",
    "CosineAnnealingLR",
    "OneCycleLR",
]
DEFAULT_PARAMS = {
    "StepLR": {"step_size": 25, "gamma": 0.5},
    "ExponentialLR": {"gamma": 0.5},
    "CosineAnnealingWarmRestarts": {"T_0": 25},
    "ConstantLR": {"factor": 1.0},
    "MultiplicativeLR": {"lr_lambda": lambda epoch: 0.95},
    "MultiStepLR": {"milestones": [25, 50]},
    "CyclicLR": {"step_size_up": 25},
}
STEPS = 100

st.set_page_config(
    page_title="LR Scheduler Compare",
    page_icon="🇿🇦",
    layout="centered",
    initial_sidebar_state="auto",
    menu_items=None
)

if 'scheduler_params' not in st.session_state:
    st.session_state.scheduler_params = deepcopy(DEFAULT_PARAMS)

# Variables to track when the sequential scheduler is added or removed
if 'sequential_modified' not in st.session_state:
    st.session_state.scheduler_list = set()
    st.session_state.sequential_modified = False

st.title("Compare Learning Rate Schedulers")

scheduler_names = st.pills(
    "Selected Schedulers",
    options=SCHEDULERS + ["Sequential scheduler"],
    default=DEFAULTS,
    selection_mode="multi",
)
if "Sequential scheduler" in scheduler_names and "Sequential scheduler" not in st.session_state.scheduler_list:
    st.session_state.sequential_modified = True
if "Sequential scheduler" not in scheduler_names and "Sequential scheduler" in st.session_state.scheduler_list:
    _ = st.session_state.scheduler_params.pop("SequentialLR", None)
st.session_state.scheduler_list = set(scheduler_names)
for name in scheduler_names:
    if name not in st.session_state.scheduler_params:
        st.session_state.scheduler_params[name] = {}

def build_param_update_form(name, scheduler_params=None, container_type="form"):
    """Builds a form for updating scheduler parameters."""
    container = st.form if container_type == "form" else st.container
    default_scheduler_params = extract_numeric_and_string_params(name)
    # Update defaults
    if name in DEFAULT_PARAMS:
        for key, value in DEFAULT_PARAMS[name].items():
            if key not in default_scheduler_params:
                default_scheduler_params[key] = {"type": type(value).__name__, "default": value, "choices": []}
            else:
                default_scheduler_params[key]["default"] = value

    if scheduler_params is None:
        scheduler_params = {name: default_scheduler_params}
    with container(key=f"{name}-form"):
        for arg_name, args in default_scheduler_params.items():
            if args["type"] == "str":
                value = st.selectbox(
                    arg_name,
                    key=f"{name}-{arg_name}",
                    options=args["choices"],
                    index=0 if args["default"] is None else args["choices"].index(args["default"]),
                )
            elif args["type"] == "list":
                type_ = type(args["default"][0])
                value = st.text_input(
                    arg_name,
                    value=','.join(map(str, args["default"])),
                )
                value = [type_(v.strip()) for v in value.split(',') if v.strip()]
            else:
                value = st.number_input(
                    arg_name,
                    key=f"{name}-{arg_name}",
                    min_value=None,
                    max_value=None,
                    value=args["default"],
                    placeholder="None" if args["default"] is None else None,
                    step=None,
                    format="%0.4f" if args["type"] in ["float"] else "%s",
                )
            if args["type"] == "int" and value is not None:
                value = int(value)
            scheduler_params[name][arg_name] = value
            if value is None:
                if name in DEFAULT_PARAMS and arg_name in DEFAULT_PARAMS[name]:
                    scheduler_params[name][arg_name] = DEFAULT_PARAMS[name][arg_name]
                else:
                    _ = scheduler_params[name].pop(arg_name)
        if container_type == "form":
            update = st.form_submit_button("Update", type="primary")
            if update:
                st.rerun()

@st.dialog("Configure Schedulers")
def _modify_scheduler_params(name, params):
    build_param_update_form(name, params, container_type="form")

if "Sequential scheduler" in scheduler_names:

    def _update_state():
        st.session_state.sequential_modified = True

    with st.expander("Configure sequential scheduler:", expanded=True):
        num_phases = st.number_input(
            "Number of Scheduler Phases",
            min_value=2,
            max_value=5,
            value=2,
            step=1,
            on_change=_update_state
        )
        c1, c2, c3 = st.columns([0.50, 0.3, 0.2])
        c1.write("Scheduler")
        c2.write("% Steps")
        c3.markdown("Customize")

        phase_scheds, phase_steps, phase_btns = {}, {}, {}
        if st.session_state.sequential_modified:
            st.session_state.phase_params = {}
        for i in range(num_phases):
            phase_scheds[i] = c1.selectbox(
                f"Scheduler {i+1}",
                options=SCHEDULERS,
                index=3 if i == 0 else 2,  # Default to "LinearLR" for first, "ConstantLR" for others
                label_visibility="collapsed",
            )
            phase_steps[i] = c2.number_input(
                f"Steps for Scheduler {i+1}",
                min_value=0.,
                max_value=1.,
                value=1.0/num_phases,
                step=0.05,
                label_visibility="collapsed",
            )
            if st.session_state.sequential_modified:
                st.session_state.phase_params[i] = {phase_scheds[i]: DEFAULT_PARAMS.get(phase_scheds[i], {})}
            phase_btns[i] = c3.button(
                "Modify", key=f"modify-{i}", type="secondary",
                use_container_width=True
            )
        for i in range(num_phases):
            if phase_btns[i]:
                _modify_scheduler_params(phase_scheds[i], st.session_state.phase_params[i])
                st.session_state.sequential_modified = False
            # st.write(st.session_state.phase_params[i])

        schedulers = [
            {"name": phase_scheds[i], "step": phase_steps[i]} | st.session_state.phase_params[i]
            for i in range(num_phases)
        ]

        if abs(sum(phase_steps.values()) - 1.0) < 1e-5:
            ready = True
        else:
            ready = False
            st.warning("The sum of steps for all schedulers must equal 1.0. "
                       "Please adjust the values accordingly.")
        add_scheduler = st.button(
            "Add or Update Scheduler",
            disabled=not ready
        )
        if add_scheduler:
            st.session_state.scheduler_params["SequentialLR"] = {
                "schedulers": schedulers
            }

if len(scheduler_names) > 0:
    col1, col2 = st.columns(2)
    lr = col1.number_input(
        "Initial Learning Rate", min_value=0.0, max_value=1.0, value=1e-3, step=1e-4, format="%0.5f"
    )
    plot_lib = col2.selectbox(
        "Plotting Library",
        options=["Matplotlib", "Streamlit"],
        index=1,
        help="Choose the library to use for plotting the learning rates."
    )

    steps = STEPS
    # steps = col2.number_input(
    #     "Number of Steps",
    #     min_value=1,
    #     max_value=1000,
    #     value=100,
    #     step=10,
    #     disabled=True
    # )

    # st.write(st.session_state.scheduler_params)
    lrs = []
    for name in scheduler_names:
        if name == "Sequential scheduler":
            continue
        kwargs = st.session_state.scheduler_params.get(name, {})
        if not isinstance(kwargs, dict):
            raise ValueError(f"Parameters for '{name}' should be a dictionary.")
        optimizer, scheduler = scheduler_wrapper(name, lr, steps, **kwargs)
        lrs_ = iterate_scheduler(optimizer, scheduler, steps)
        lrs.append({"name": name, "lrs": lrs_})

    if "Sequential scheduler" in scheduler_names and 'SequentialLR' in st.session_state.scheduler_params:
        for i, sched_params in enumerate(st.session_state.scheduler_params["SequentialLR"]["schedulers"]):
            steps_ = int(steps * sched_params["step"])
            if i == 0:
                opt_, sched_ = scheduler_wrapper(
                    sched_params["name"], lr, steps_, **DEFAULT_PARAMS.get(sched_params["name"], {}),
                )
                scheds = [sched_]
                milestones = [steps_]
            else:
                opt_, sched_ = scheduler_wrapper(
                    sched_params["name"], lr, steps_, optimizer=opt_,
                    **DEFAULT_PARAMS.get(sched_params["name"], {})
                )
                scheds.append(sched_)
                milestones.append(steps_ + milestones[-1])
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            opt_,
            schedulers=scheds,
            milestones=milestones[:-1]  # Exclude the last milestone as it is not needed
        )
        lrs_ = iterate_scheduler(opt_, scheduler, steps)
        lrs.append({"name": "SequentialLR", "lrs": lrs_})

    if plot_lib == "Matplotlib":
        # Plot with Matplotlib
        fig = plot_lrs(lrs, title=None)
        st.pyplot(fig)
    else:
        # Plot with Streamlit
        lrs_ = {}
        for lr_info in lrs:
            name = lr_info['name']
            lrs_[name] = lr_info['lrs']
        lrs_["Step"] = list(range(1, steps + 1))
        st.line_chart(lrs_, x="Step", y_label="Learning Rate", use_container_width=True)

    names_ = [n for n in scheduler_names if n != "Sequential scheduler"]
    if len(names_) > 0:
        tabs = st.tabs(names_)
        for name, tab in zip(scheduler_names, tabs):
            with tab:
                build_param_update_form(name, st.session_state.scheduler_params)
