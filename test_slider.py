import reflex as rx

class State(rx.State):
    val: float = 0.5
    
    def set_val(self, v: list[int | float] | int | float):
        print(f"DEBUG: set_val triggered with v={v}, type={type(v)}")
        if isinstance(v, list):
            self.val = float(v[0])
        else:
            self.val = float(v)
            
def index():
    return rx.vstack(
        rx.heading(f"Value: {State.val}"),
        rx.slider(default_value=[0.5], on_change=State.set_val, min_=0, max_=1, step=0.01)
    )

app = rx.App()
app.add_page(index)
