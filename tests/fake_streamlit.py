"""Minimal stand-in for `streamlit`, used to execute app.py without a browser.

Every widget returns its default value; `press=True` makes all buttons return True and
`check=True` makes unchecked checkboxes return True, so that most branches of app.py run."""
import types


class _Rerun(Exception):
    pass


class _Ctx:
    """Context manager that also forwards widget calls (columns, tabs, expanders) to the fake st."""
    st = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(_Ctx.st, name)


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def make(press=False, check=False, uploaded=None):
    st = types.ModuleType("streamlit")
    st.session_state = _State()
    st.calls = []
    _Ctx.st = st

    def rec(name):
        def f(*a, **k):
            st.calls.append(name)
            return _Ctx()
        return f

    for name in ("set_page_config", "title", "caption", "subheader", "header", "markdown", "latex", "code", "write",
                 "error", "warning", "info", "success", "dataframe", "table", "pyplot", "expander", "divider",
                 "metric", "spinner"):
        setattr(st, name, rec(name))

    st.tabs = lambda labels: [_Ctx() for _ in labels]
    st.columns = lambda spec: [_Ctx() for _ in (range(spec) if isinstance(spec, int) else spec)]
    st.radio = lambda label, options, index=0, **k: list(options)[index]
    st.selectbox = lambda label, options, index=0, **k: list(options)[index]
    st.multiselect = lambda label, options, default=None, **k: list(default or [])
    st.slider = lambda label, min_value=None, max_value=None, value=None, step=None, **k: (min_value if value is None else value)
    st.number_input = lambda label, min_value=None, max_value=None, value=0.0, **k: value
    st.checkbox = lambda label, value=False, **k: (True if check else value)
    st.text_input = lambda label, value="", **k: value
    st.text_area = lambda label, value="", **k: value
    st.button = lambda label, **k: press
    st.file_uploader = lambda *a, **k: uploaded
    st.data_editor = lambda df, **k: df
    st.download_button = lambda label, data, **k: (st.calls.append("download:" + label), False)[1]
    st.rerun = lambda: (_ for _ in ()).throw(_Rerun())
    st.sidebar = st
    return st
