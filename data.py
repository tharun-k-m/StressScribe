from pynput import keyboard, mouse
import pandas as pd
import time
import threading

key_events = []
mouse_events = []

def on_press(key):
    try:
        key_events.append({
            'event': 'key_down',
            'key': key.char,
            'time': time.time()
        })
    except AttributeError:
        key_events.append({
            'event': 'key_down',
            'key': str(key),
            'time': time.time()
        })

def on_release(key):
    key_events.append({
        'event': 'key_up',
        'key': str(key),
        'time': time.time()
    })
    if key == keyboard.Key.esc:
        # Stop keyboard listener
        return False

def on_move(x, y):
    mouse_events.append({'event': 'move', 'x': x, 'y': y, 'time': time.time()})

def on_click(x, y, button, pressed):
    mouse_events.append({
        'event': 'click',
        'x': x,
        'y': y,
        'button': str(button),
        'pressed': pressed,
        'time': time.time()
    })

def on_scroll(x, y, dx, dy):
    mouse_events.append({'event': 'scroll', 'x': x, 'y': y, 'dx': dx, 'dy': dy, 'time': time.time()})

if __name__ == "__main__":
    print("Recording... (Press ESC to stop)")
    
    # Start listeners
    kl = keyboard.Listener(on_press=on_press, on_release=on_release)
    ml = mouse.Listener(on_move=on_move, on_click=on_click, on_scroll=on_scroll)
    
    kl.start()
    ml.start()

    # Wait for the keyboard listener to stop (when ESC is pressed)
    kl.join()
    
    # Stop the mouse listener manually after the keyboard listener has stopped
    ml.stop()

    # Save data
    pd.DataFrame(key_events).to_csv("keystrokes.csv", index=False)
    pd.DataFrame(mouse_events).to_csv("mouse.csv", index=False)
    print("Data saved! keystrokes.csv and mouse.csv generated.")