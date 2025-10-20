import pandas as pd
import numpy as np
import os

FEATURE_COLUMNS = ['typing_speed', 'avg_key_hold_time', 'key_press_count', 'avg_mouse_speed', 'std_mouse_speed', 'mouse_move_count']

def extract_features_from_window(df_k, df_m):
    features = {}

    key_downs = df_k[df_k['event'] == 'key_down']
    key_ups = df_k[df_k['event'] == 'key_up']

    # Typing features
    # Use max/min time from all events to define window duration
    if len(df_k) > 1:
        total_time = df_k['time'].max() - df_k['time'].min() + 1e-6
        features['typing_speed'] = len(key_downs) / total_time
    else:
        features['typing_speed'] = 0
    
    durations = []
    # Find keys that have at least one down and one up event in the window
    keys_with_pair = set(key_downs['key'].unique()) & set(key_ups['key'].unique())
    
    for k in keys_with_pair:
        downs = df_k[(df_k['key'] == k) & (df_k['event'] == 'key_down')]['time'].values
        ups = df_k[(df_k['key'] == k) & (df_k['event'] == 'key_up')]['time'].values
        # Only consider the first pair to avoid mismatch issues in a short window
        if len(downs) > 0 and len(ups) > 0:
            durations.append(abs(ups[0] - downs[0]))

    features['avg_key_hold_time'] = np.mean(durations) if durations else 0
    features['key_press_count'] = len(key_downs)

    # Mouse features
    moves = df_m[df_m['event'] == 'move']
    features['mouse_move_count'] = len(moves)

    if len(moves) > 1:
        dx = moves['x'].diff().dropna()
        dy = moves['y'].diff().dropna()
        dt = moves['time'].diff().dropna()
        
        # Calculate velocity for steps where dt > 0
        valid_steps = dt > 1e-6
        if valid_steps.any():
            velocity = np.sqrt(dx[valid_steps]**2 + dy[valid_steps]**2) / dt[valid_steps]
            features['avg_mouse_speed'] = velocity.mean()
            features['std_mouse_speed'] = velocity.std() if len(velocity) > 1 else 0
        else:
            features['avg_mouse_speed'] = 0
            features['std_mouse_speed'] = 0
    else:
        features['avg_mouse_speed'] = 0
        features['std_mouse_speed'] = 0

    return features

def extract_features(keystroke_file, mouse_file, label=None, window_size=10):
    try:
        df_k = pd.read_csv(keystroke_file)
        df_m = pd.read_csv(mouse_file)
    except FileNotFoundError as e:
        print(f"❌ Error loading data: {e}. Ensure you have run data.py first.")
        return pd.DataFrame()

    if df_k.empty and df_m.empty:
        print("⚠️ Both keystroke and mouse files are empty.")
        return pd.DataFrame()

    # Handle cases where one file might be empty
    k_min = df_k['time'].min() if not df_k.empty else float('inf')
    m_min = df_m['time'].min() if not df_m.empty else float('inf')
    k_max = df_k['time'].max() if not df_k.empty else float('-inf')
    m_max = df_m['time'].max() if not df_m.empty else float('-inf')

    start_time = min(k_min, m_min)
    end_time = max(k_max, m_max)

    if end_time <= start_time:
         print("⚠️ Insufficient time range for feature extraction.")
         return pd.DataFrame()

    windows = np.arange(start_time, end_time, window_size)
    all_features = []

    for w_start in windows:
        w_end = w_start + window_size
        k_win = df_k[(df_k['time'] >= w_start) & (df_k['time'] < w_end)]
        m_win = df_m[(df_m['time'] >= w_start) & (df_m['time'] < w_end)]
        
        # Extract features if there is any activity in the window
        if len(k_win) > 0 or len(m_win) > 0:
            f = extract_features_from_window(k_win, m_win)
            if label is not None:
                f['label'] = label
            f['window_start'] = w_start
            f['window_end'] = w_end
            all_features.append(f)

    df_out = pd.DataFrame(all_features)
    
    # Fill any missing feature columns with 0.0 (important for consistent structure)
    for col in FEATURE_COLUMNS:
        if col not in df_out.columns:
            df_out[col] = 0.0

    # TRAINING DATA LOGIC: Only save/append if a label is provided (i.e., for training)
    if label is not None:
        if not os.path.exists("features.csv"):
            df_out.to_csv("features.csv", index=False)
            print("✅ Created features.csv with multiple rows")
        else:
            existing = pd.read_csv("features.csv")
            updated = pd.concat([existing, df_out], ignore_index=True)
            updated.to_csv("features.csv", index=False)
            print(f"✅ Appended {len(df_out)} new rows to features.csv")

    return df_out

if __name__ == "__main__":
    print("Extracting multiple feature samples from one recording...")
    label_input = input("Enter label (0 = relaxed, 1 = stressed): ")
    try:
        label = int(label_input)
    except ValueError:
        print("Invalid label. Defaulting to None.")
        label = None
        
    extract_features("keystrokes.csv", "mouse.csv", label=label, window_size=10)