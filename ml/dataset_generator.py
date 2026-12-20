import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_realistic_ir_dataset():
    """
    Generates 60 minutes of realistic dual IR sensor data for people counting
    Covers: empty room, single person entries/exits, two people together
    """
    
    print("🎯 Generating 60 minutes of realistic IR sensor data...")
    
    # Configuration
    duration_minutes = 60
    samples_per_second = 10  # 100ms intervals
    total_samples = duration_minutes * 60 * samples_per_second
    
    # Initialize arrays
    timestamps = []
    entrance_sensor = []
    exit_sensor = []
    people_count = []
    
    current_time = 0  # milliseconds
    current_people = 0
    sample_count = 0
    
    # Event probabilities (realistic distribution)
    event_probabilities = {
        'empty_room': 0.4,      # 40% empty
        'single_person': 0.45,  # 45% 1 person  
        'two_people': 0.15      # 15% 2 people
    }
    
    print("📊 Event distribution:")
    for event, prob in event_probabilities.items():
        print(f"   {event}: {prob*100}%")
    
    while sample_count < total_samples:
        # Decide what happens in this time segment
        event_type = np.random.choice(
            ['empty_room', 'single_person', 'two_people'],
            p=[event_probabilities['empty_room'], 
               event_probabilities['single_person'], 
               event_probabilities['two_people']]
        )
        
        if event_type == 'empty_room':
            # Empty room period (30-120 seconds)
            duration = random.randint(30, 120) * samples_per_second
            for i in range(duration):
                if sample_count >= total_samples:
                    break
                timestamps.append(current_time)
                entrance_sensor.append(0)
                exit_sensor.append(0)
                people_count.append(0)
                current_time += 100  # 100ms
                sample_count += 1
                
        elif event_type == 'single_person':
            # Single person activities
            if current_people == 0:
                # Person enters
                duration = generate_single_person_entry()
                for state in duration:
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(state[0])
                    exit_sensor.append(state[1])
                    people_count.append(state[2])
                    current_time += 100
                    sample_count += 1
                current_people = 1
                
                # Person stays for a while (20-180 seconds)
                stay_duration = random.randint(20, 180) * samples_per_second
                for i in range(stay_duration):
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(0)
                    exit_sensor.append(0)
                    people_count.append(1)
                    current_time += 100
                    sample_count += 1
                    
                # Person exits
                duration = generate_single_person_exit()
                for state in duration:
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(state[0])
                    exit_sensor.append(state[1])
                    people_count.append(state[2])
                    current_time += 100
                    sample_count += 1
                current_people = 0
                
        elif event_type == 'two_people':
            # Two people activities
            if current_people == 0:
                # Two people enter together
                duration = generate_two_people_entry()
                for state in duration:
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(state[0])
                    exit_sensor.append(state[1])
                    people_count.append(state[2])
                    current_time += 100
                    sample_count += 1
                current_people = 2
                
                # They stay for a while (30-120 seconds)
                stay_duration = random.randint(30, 120) * samples_per_second
                for i in range(stay_duration):
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(0)
                    exit_sensor.append(0)
                    people_count.append(2)
                    current_time += 100
                    sample_count += 1
                    
                # They exit (together or separately)
                if random.random() < 0.7:  # 70% exit together
                    duration = generate_two_people_exit_together()
                else:  # 30% exit separately
                    duration = generate_two_people_exit_separate()
                    
                for state in duration:
                    if sample_count >= total_samples:
                        break
                    timestamps.append(current_time)
                    entrance_sensor.append(state[0])
                    exit_sensor.append(state[1])
                    people_count.append(state[2])
                    current_time += 100
                    sample_count += 1
                current_people = 0
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'entrance_sensor': entrance_sensor,
        'exit_sensor': exit_sensor,
        'people_count': people_count
    })
    
    # Add some random noise/sensor errors (2% of samples)
    error_indices = np.random.choice(len(df), int(0.02 * len(df)), replace=False)
    for idx in error_indices:
        if random.random() < 0.5:
            df.loc[idx, 'entrance_sensor'] = 1 - df.loc[idx, 'entrance_sensor']
        else:
            df.loc[idx, 'exit_sensor'] = 1 - df.loc[idx, 'exit_sensor']
    
    return df

def generate_single_person_entry():
    """Generate sensor pattern for single person entering"""
    # Pattern: [entrance, exit, people_count]
    pattern = [
        [0, 0, 0],  # Start empty
        [1, 0, 0],  # Entrance triggered
        [1, 0, 0],  # Still in entrance
        [0, 1, 0],  # Moved to exit
        [0, 1, 0],  # Still in exit
        [0, 0, 1]   # Fully inside
    ]
    # Add some random variations in duration
    varied_pattern = []
    for state in pattern:
        repeats = random.randint(1, 3)  # Each state lasts 1-3 samples
        varied_pattern.extend([state] * repeats)
    return varied_pattern

def generate_single_person_exit():
    """Generate sensor pattern for single person exiting"""
    pattern = [
        [0, 0, 1],  # Start with 1 person
        [0, 1, 1],  # Exit triggered
        [0, 1, 1],  # Still in exit
        [1, 0, 1],  # Moved to entrance (exiting)
        [1, 0, 1],  # Still in entrance
        [0, 0, 0]   # Fully outside
    ]
    varied_pattern = []
    for state in pattern:
        repeats = random.randint(1, 3)
        varied_pattern.extend([state] * repeats)
    return varied_pattern

def generate_two_people_entry():
    """Generate sensor pattern for two people entering together - THE CRITICAL CASE"""
    # This is the pattern your current system struggles with
    pattern = [
        [0, 0, 0],  # Start empty
        [1, 0, 0],  # First person at entrance
        [1, 0, 0],  # Both at entrance (quick succession)
        [1, 1, 0],  # First triggers exit, second still at entrance
        [1, 1, 0],  # Both sensors active (overlap)
        [0, 1, 0],  # First fully in, second triggering exit
        [0, 1, 0],  # Second still at exit
        [0, 0, 2]   # Both fully inside
    ]
    varied_pattern = []
    for state in pattern:
        repeats = random.randint(1, 2)  # Faster movement for two people
        varied_pattern.extend([state] * repeats)
    return varied_pattern

def generate_two_people_exit_together():
    """Two people exiting simultaneously"""
    pattern = [
        [0, 0, 2],  # Start with 2 people
        [0, 1, 2],  # First at exit
        [0, 1, 2],  # Both at exit (quick)
        [1, 1, 2],  # First at entrance, second at exit
        [1, 1, 2],  # Both sensors active
        [1, 0, 2],  # Second at entrance
        [1, 0, 2],  # Both at entrance
        [0, 0, 0]   # Both outside
    ]
    varied_pattern = []
    for state in pattern:
        repeats = random.randint(1, 2)
        varied_pattern.extend([state] * repeats)
    return varied_pattern

def generate_two_people_exit_separate():
    """Two people exiting one after another"""
    # First person exits
    pattern = generate_single_person_exit()
    # Update people count from 2 to 1 during first exit
    for state in pattern:
        if state[2] == 0:  # When room becomes empty in single pattern
            state[2] = 1   # For two people, first exit leaves 1 person
        elif state[2] == 1:  # When room has 1 person in single pattern  
            state[2] = 2   # For two people, start with 2 people
    
    # Add gap between exits (5-15 seconds)
    gap_duration = random.randint(5, 15) * 10  # 10 samples per second
    gap_pattern = [[0, 0, 1]] * gap_duration
    pattern.extend(gap_pattern)
    
    # Second person exits
    second_exit = generate_single_person_exit()
    # Update people count for second exit (1 → 0)
    pattern.extend(second_exit)
    
    return pattern

def analyze_dataset(df):
    """Analyze the generated dataset"""
    print("\n📈 DATASET ANALYSIS:")
    print(f"   Total samples: {len(df):,}")
    print(f"   Duration: {len(df) / 600:.1f} minutes")
    
    print("\n👥 People Count Distribution:")
    count_dist = df['people_count'].value_counts().sort_index()
    for count, freq in count_dist.items():
        percentage = (freq / len(df)) * 100
        print(f"   {count} people: {freq:,} samples ({percentage:.1f}%)")
    
    print("\n🔴 Sensor Activity:")
    entrance_activity = (df['entrance_sensor'] == 1).sum()
    exit_activity = (df['exit_sensor'] == 1).sum()
    print(f"   Entrance sensor active: {entrance_activity:,} samples ({(entrance_activity/len(df))*100:.1f}%)")
    print(f"   Exit sensor active: {exit_activity:,} samples ({(exit_activity/len(df))*100:.1f}%)")
    
    # Find transition patterns
    print("\n🔄 Common Transitions:")
    transitions = []
    for i in range(1, len(df)):
        if df['people_count'].iloc[i] != df['people_count'].iloc[i-1]:
            transition = f"{df['people_count'].iloc[i-1]}→{df['people_count'].iloc[i]}"
            transitions.append(transition)
    
    from collections import Counter
    transition_counts = Counter(transitions)
    for trans, count in transition_counts.most_common():
        print(f"   {trans}: {count} times")

# Generate and save the dataset
if __name__ == "__main__":
    df = generate_realistic_ir_dataset()
    analyze_dataset(df)
    
    # Save to CSV
    filename = f"ir_sensor_dataset_{len(df)//600}min.csv"
    df.to_csv(filename, index=False)
    print(f"\n💾 Dataset saved as: {filename}")
    
    # Print sample of the data
    print("\n📋 Sample of generated data:")
    print(df.head(20).to_string())
    
    print(f"\n✅ 60-minute dataset generation complete!")
    print("   Use this file for training your ML model in Google Colab")