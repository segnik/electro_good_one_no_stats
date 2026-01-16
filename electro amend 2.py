import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import savemat, loadmat
import warnings

warnings.filterwarnings('ignore')

# %% Load and Preprocess – Disk-Based + Correct Attribute Path
file_name_psd = r'D:\Segni files\SCO N6C9 D120\N6C9 - Bros - D120- TTX__00.brw'
output_dir = r'D:\temp_brw'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Explore HDF5 structure
with h5py.File(file_name_psd, 'r') as f:
    print("Available keys:", list(f.keys()))
    # For nested structure in /Well_A1
    if 'Well_A1' in f:
        print("/Well_A1 keys:", list(f['Well_A1'].keys()))

    # Read attributes from root
    fs = f.attrs['SamplingRate']
    minDig = f.attrs['MinDigitalValue']
    maxDig = f.attrs['MaxDigitalValue']
    minAna = f.attrs['MinAnalogValue']  # in µV
    maxAna = f.attrs['MaxAnalogValue']  # in µV

print(f"Sampling rate: {fs} Hz")
print(f"Digital range: [{minDig}, {maxDig}]")
print(f"Analog range: [{minAna}, {maxAna}] µV")

# Parameters
num_channels_total = 4096
num_channels_use = 1000
num_samples_to_read = 1000000  # ~5 sec at 20 kHz

# Stim & artifact info
stim_times = np.arange(0.36, 4.8 + 0.4, 0.4)
artifact_window_ms = 10
artifact_samples = int(artifact_window_ms * fs / 1000)

# Precompute artifact mask over time
artifact_mask_time = np.zeros(num_samples_to_read, dtype=bool)
for t_stim in stim_times:
    center_samp = int(round(t_stim * fs))
    start_idx = max(0, center_samp - artifact_samples)
    end_idx = min(num_samples_to_read, center_samp + artifact_samples)
    artifact_mask_time[start_idx:end_idx] = True

# === PROCESS IN CHUNKS ===
chunk_size = 10000
num_chunks = int(np.ceil(num_samples_to_read / chunk_size))

output_file = os.path.join(output_dir, 'trace_uV_cleaned.mat')

# In Python, we'll store data in a dictionary and save as .mat
# For large data, consider using HDF5 or memory-mapped numpy arrays
trace_uV = np.zeros((num_channels_use, num_samples_to_read), dtype=np.float64)

with h5py.File(file_name_psd, 'r') as f:
    raw_dataset = f['/Well_A1/Raw']

    for c in range(num_chunks):
        start_samp = c * chunk_size
        end_samp = min((c + 1) * chunk_size, num_samples_to_read)
        chunk_len = end_samp - start_samp

        print(f'Processing chunk {c + 1}/{num_chunks} (samples {start_samp} to {end_samp - 1})')

        # Read raw data for this time window (all channels)
        # HDF5 indexing in Python is 0-based
        start_idx_1D = start_samp * num_channels_total
        count_1D = chunk_len * num_channels_total

        # Read the chunk
        raw_chunk_1D = raw_dataset[start_idx_1D:start_idx_1D + count_1D]

        # Reshape and select first 1000 channels
        raw_chunk = raw_chunk_1D.reshape(num_channels_total, chunk_len, order='F')  # MATLAB uses column-major
        selected_chunk = raw_chunk[:num_channels_use, :].astype(np.float64)

        # Convert to µV
        uV_chunk = (selected_chunk - minDig) / (maxDig - minDig) * (maxAna - minAna) + minAna

        # Clean artifacts
        artifact_mask_chunk = artifact_mask_time[start_samp:end_samp]
        if np.any(artifact_mask_chunk):
            uV_chunk[:, artifact_mask_chunk] = np.nan
            # Fill missing values with linear interpolation
            for ch in range(num_channels_use):
                mask = ~np.isnan(uV_chunk[ch, :])
                if np.any(mask):
                    x = np.arange(chunk_len)
                    uV_chunk[ch, :] = np.interp(x, x[mask], uV_chunk[ch, mask])

        # Store in array
        trace_uV[:, start_samp:end_samp] = uV_chunk

# ✅ FIX: Save as HDF5 using the same variable `output_file`, but with .h5 extension
output_h5_file = output_file.replace('.mat', '.h5')
with h5py.File(output_h5_file, 'w') as h5f:
    h5f.create_dataset('trace_uV', data=trace_uV, compression='gzip')
    h5f.attrs['fs'] = fs
print(f'✅ Preprocessing complete. Data saved to: {output_h5_file}')

# %% Continue from disk-stored data (low RAM)
# ✅ FIX: Load from the correct HDF5 file, NOT .mat
output_file = r'D:\temp_brw\trace_uV_cleaned.mat'  # You keep this variable name
h5_file_to_load = output_file.replace('.mat', '.h5')  # But load the .h5 version

# Load using h5py, not loadmat
with h5py.File(h5_file_to_load, 'r') as f_load:
    trace_uV = f_load['trace_uV'][:]
    fs = f_load.attrs['fs']

# Get dimensions
num_channels = trace_uV.shape[0]  # Should be 1000
num_samples = trace_uV.shape[1]  # Should be 1e6

# Time vector
t = np.arange(num_samples) / fs

# Select a channel to plot
channel_idx = 9  # Python uses 0-based indexing (so 9 = channel 10 in MATLAB)

# Get the trace
trace = trace_uV[channel_idx, :]

# Apply detrend only (no 50 Hz notch filter)
trace_detrended = signal.detrend(trace)

# Bandpass filter for spike potentials (300-7000 Hz)
b, a = signal.butter(4, [300, 7000], btype='bandpass', fs=fs)
trace_filtered = signal.filtfilt(b, a, trace_detrended)
trace_final_for_plotting = signal.detrend(trace_filtered)

# Plot 1: Final processed trace
save_folder = r'D:\Segni files\figures and results'
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

plt.figure(figsize=(12, 4))
plt.plot(t, trace_final_for_plotting)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (µV)')
plt.ylim([-40, 40])
plt.xlim([0, 0.02])
plt.title(f'Channel {channel_idx + 1} Trace (Filtered 300-7000 Hz)')
plt.grid(True)
plt.tight_layout()

full_path = os.path.join(save_folder, 'trace_final_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# Plot 2: Basic trace (raw data)
plt.figure(figsize=(12, 4))
plt.plot(t, trace)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (µV)')
plt.ylim([-40, 100])
plt.xlim([0, 0.02])
plt.title(f'Channel {channel_idx + 1} Raw Trace')
plt.grid(True)
plt.tight_layout()

full_path = os.path.join(save_folder, 'trace_basic_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# Plot 3: Detrended trace (no filtering)
plt.figure(figsize=(12, 4))
plt.plot(t, trace_detrended)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (µV)')
plt.ylim([-40, 40])
plt.xlim([0, 0.02])
plt.title(f'Channel {channel_idx + 1} Detrended Trace')
plt.grid(True)
plt.tight_layout()

full_path = os.path.join(save_folder, 'trace_detrended_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

print('✅ Processing complete without 50 Hz notch filter!')

# ==================== PSD FOR ALL CHANNELS ====================
print("\nComputing PSD for all channels...")

win_sec = 2
win_samples = int(win_sec * fs)
noverlap = int(0.5 * win_samples)
nfft = int(2 ** np.ceil(np.log2(win_samples)))
freqs = np.fft.rfftfreq(nfft, 1 / fs)
max_freq = 500
idx_plot = freqs <= max_freq

Pxx_all = np.zeros((len(freqs), num_channels))

for ch in range(num_channels):
    signal_ch = trace_uV[ch, :]

    # Only detrend - NO notch filter
    signal_ch = signal.detrend(signal_ch)

    # Compute PSD using Welch method
    freqs_ch, Pxx = signal.welch(signal_ch, fs=fs, window='hann',
                                 nperseg=win_samples, noverlap=noverlap,
                                 nfft=nfft, scaling='density')
    Pxx_all[:, ch] = Pxx

    if (ch + 1) % 50 == 0 or ch == num_channels - 1:
        print(f'  ... done {ch + 1}/{num_channels}')

# Plot PSD (0-500 Hz)
plt.figure(figsize=(10, 6))
for ch in range(num_channels):
    plt.semilogy(freqs[idx_plot], Pxx_all[idx_plot, ch], linewidth=0.8, alpha=0.7)

plt.xlabel('Frequency (Hz)')
plt.ylabel('Power / Frequency ($\mu V^2$/Hz)')
plt.title('PSD of All Channels (0-500 Hz) - No Notch Filter')
plt.grid(True)
plt.box(True)
plt.xlim([0, max_freq])
plt.ylim([1e-8, 1e2])  # Adjust based on your data
plt.tight_layout()

full_path = os.path.join(save_folder, 'psd_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

print('✅ PSD computation complete!')

# Optional: Save PSD results
psd_output_file = os.path.join(save_folder, 'psd_results_c9.mat')
savemat(psd_output_file, {
    'Pxx_all': Pxx_all,
    'freqs': freqs,
    'fs': fs,
    'channel_indices': np.arange(num_channels) + 1  # 1-based indexing for MATLAB compatibility
}, do_compression=True)
print(f'PSD results saved to: {psd_output_file}')

# ==================== THETA POWER (4–8 Hz) ====================
print("\nAnalyzing theta power...")
theta_band = [4, 8]
theta_mask = (freqs >= theta_band[0]) & (freqs <= theta_band[1])

if np.any(theta_mask):
    theta_power_per_ch = np.mean(Pxx_all[theta_mask, :], axis=0)  # shape: 1000,
    avg_theta_power = np.mean(theta_power_per_ch)
    print(f'Average theta (4-8 Hz) power across channels: {avg_theta_power:.2e} µV²/Hz')

    # Additional: Plot theta power distribution
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, num_channels + 1), theta_power_per_ch)
    plt.xlabel('Channel')
    plt.ylabel('Theta Power (µV²/Hz)')
    plt.title('Theta (4-8 Hz) Power Distribution Across Channels')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'theta_distribution_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()
else:
    warnings.warn('No frequency bins in theta band.')

# ==================== SPECTROGRAM FOR ONE CHANNEL ====================
print("\nGenerating spectrogram...")
target_ch = channel_idx  # Using channel_idx from your script (which is 9)
signal_spec = trace_uV[target_ch, :].copy()
signal_spec = signal.detrend(signal_spec)

# NO notch filter here either

# Spectrogram parameters
win_sec_spec = 1
win_samples_spec = int(win_sec_spec * fs)
noverlap_spec = int(0.75 * win_samples_spec)
nfft_spec = max(256, int(2 ** np.ceil(np.log2(win_samples_spec))))

# Compute spectrogram
freqs_spec, times_spec, Sxx = signal.spectrogram(
    signal_spec, fs=fs, window='hann',
    nperseg=win_samples_spec, noverlap=noverlap_spec,
    nfft=nfft_spec, scaling='density', mode='psd'
)

# Convert to dB
P_spec_dB = 10 * np.log10(Sxx + np.finfo(float).eps)

# Limit to 500 Hz for plotting
max_freq_spec = 500
freq_mask_spec = freqs_spec <= max_freq_spec
F_plot = freqs_spec[freq_mask_spec]
P_plot_dB = P_spec_dB[freq_mask_spec, :]

# Calculate percentile limits for color scaling
lowPct = np.percentile(P_plot_dB, 2)
highPct = np.percentile(P_plot_dB, 98)

# Plot spectrogram
plt.figure(figsize=(12, 8))
plt.pcolormesh(times_spec, F_plot, P_plot_dB, shading='gouraud', cmap='jet')
# Remove plt.axis('xy') or replace with plt.axis('auto') or just remove it
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.title(f'Spectrogram (0-500 Hz) - Channel {target_ch + 1}')
plt.colorbar(label='Power/Frequency (dB)')
plt.clim(lowPct, highPct)
plt.grid(True, alpha=0.3)
plt.tight_layout()

full_path = os.path.join(save_folder, 'spectral_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

print('✅ Spectrogram complete!')

# %% === 3. Theta Power Over Time (for target channel) ===
theta_mask_spec = (freqs_spec >= 4) & (freqs_spec <= 8)

if np.any(theta_mask_spec):
    # Extract theta band power
    theta_power_time = np.mean(Sxx[theta_mask_spec, :], axis=0)
    theta_power_time_dB = 10 * np.log10(theta_power_time + np.finfo(float).eps)

    # Plot theta power over time
    plt.figure(figsize=(12, 5))
    plt.plot(times_spec, theta_power_time_dB, 'b-', linewidth=1.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Theta Power (dB re 1 µV²/Hz)')
    plt.title(f'Theta Band (4-8 Hz) Power Over Time - Ch {target_ch + 1}')
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'theta_power_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Also plot histogram of theta power
    plt.figure(figsize=(10, 5))
    plt.hist(theta_power_time_dB, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Theta Power (dB)')
    plt.ylabel('Count')
    plt.title(f'Distribution of Theta Power - Ch {target_ch + 1}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'theta_histogram_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

# %% === 4. Optional: Average Spectrum (across time, for target channel) ===
avg_spectrum = np.mean(Sxx, axis=1)

plt.figure(figsize=(10, 6))
plt.semilogy(freqs_spec[freqs_spec <= 1000], avg_spectrum[freqs_spec <= 1000])
plt.xlabel('Frequency (Hz)')
plt.ylabel('Average Power (µV²/Hz)')
plt.title('Average Spectrum (0-1000 Hz)')
plt.grid(True)
plt.tight_layout()

full_path = os.path.join(save_folder, 'AVg_spec_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# %% === 5. PSD with Bandpass Filter (300-3000 Hz) ===
# Recalculate PSD with bandpass filtering
win_sec = 2
win_samples = int(win_sec * fs)
noverlap = int(0.5 * win_samples)
nfft = int(2 ** np.ceil(np.log2(win_samples)))

# Get frequency vector
freqs_psd = np.fft.rfftfreq(nfft, 1 / fs)
max_freq_plot = 500
idx_plot_psd = freqs_psd <= max_freq_plot

# Preallocate PSD matrix
Pxx_all_bp = np.zeros((len(freqs_psd), num_channels))

# Design bandpass filter (300-3000 Hz, 4th order Butterworth)
b_bp, a_bp = signal.butter(4, [300, 3000], btype='bandpass', fs=fs)

print('Computing PSD with bandpass filter (300-3000 Hz)...')

for ch in range(num_channels):
    signal_ch = trace_uV[ch, :].copy()

    # Detrend
    signal_ch = signal.detrend(signal_ch)

    # Apply bandpass filter
    signal_ch = signal.filtfilt(b_bp, a_bp, signal_ch)

    # Compute PSD
    freqs_ch, Pxx = signal.welch(signal_ch, fs=fs, window='hann',
                                 nperseg=win_samples, noverlap=noverlap,
                                 nfft=nfft, scaling='density')
    Pxx_all_bp[:, ch] = Pxx

    if (ch + 1) % 50 == 0 or ch == num_channels - 1:
        print(f'  ... done {ch + 1}/{num_channels}')

# Plot PSD (300-500 Hz - note your MATLAB code shows 300 to max_freq)
plt.figure(figsize=(10, 6))
for ch in range(num_channels):
    plt.semilogy(freqs_psd[idx_plot_psd], Pxx_all_bp[idx_plot_psd, ch],
                 linewidth=0.8, alpha=0.7)

plt.xlabel('Frequency (Hz)')
plt.ylabel('Power / Frequency (µV²/Hz)')
plt.title('PSD of All Channels (300-500 Hz) with Bandpass Filter')
plt.grid(True)
plt.box(True)
plt.xlim([300, max_freq_plot])
plt.tight_layout()

full_path = os.path.join(save_folder, 'plot_to_500_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# %% === 6. Spike Detection and Analysis ===
# Calculate total time
total_time_sec = num_samples / fs
print(f'Total recording time: {total_time_sec:.1f} seconds')

# Select channel for spike detection
ch_spike = 9  # Python 0-based (channel 10 in MATLAB)
signal_raw_spike = trace_uV[ch_spike, :].copy()

# Preprocessing
signal_detrended = signal.detrend(signal_raw_spike, type='constant')

# Apply bandpass filter (300-3000 Hz)
signal_filtered_spike = signal.filtfilt(b_bp, a_bp, signal_detrended)

# Spike detection
sd_factor = -4
threshold = sd_factor * np.std(signal_filtered_spike)
spike_indices = np.where(signal_filtered_spike < threshold)[0]

# Apply refractory period (2 ms)
refractory_period_ms = 2
refractory_samples = int(refractory_period_ms * fs / 1000)

true_spike_indices = []
if len(spike_indices) > 0:
    true_spike_indices.append(spike_indices[0])
    for idx in spike_indices[1:]:
        if idx - true_spike_indices[-1] > refractory_samples:
            true_spike_indices.append(idx)

true_spike_indices = np.array(true_spike_indices)
spike_times = true_spike_indices / fs

print(f'Channel {ch_spike + 1}: Found {len(true_spike_indices)} spikes in {total_time_sec:.1f} seconds.')
print(f'Mean firing rate: {len(true_spike_indices) / total_time_sec:.2f} Hz')

# Plot full trace with spikes
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# Top: Full filtered trace
axes[0].plot(t, signal_filtered_spike, color=[0.1, 0.1, 0.4], linewidth=0.6)
if len(true_spike_indices) > 0:
    axes[0].plot(spike_times, signal_filtered_spike[true_spike_indices],
                 'r.', markersize=8)
axes[0].axhline(y=threshold, color='r', linestyle='--', alpha=0.7, label='Threshold')
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Voltage (µV)')
axes[0].set_title(f'Full Trace ({total_time_sec:.1f} s) - Channel {ch_spike + 1} with {len(true_spike_indices)} Spikes')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

# Bottom: Raster plot
axes[1].eventplot(spike_times if len(spike_times) > 0 else [],
                  colors='black', lineoffsets=1, linelengths=0.8)
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Channel')
axes[1].set_yticks([1])
axes[1].set_yticklabels([f'Ch {ch_spike + 1}'])
axes[1].set_title('Spike Raster')
axes[1].set_ylim([0.5, 1.5])
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
full_path = os.path.join(save_folder, 'signal_filtered_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# %% === 7. Raster Plot for All Channels ===
num_channels_raster = 1000  # As per your MATLAB code
print(f'Detecting spikes in {num_channels_raster} channels...')

# Pre-allocate list for spike times
spike_times_all = []

# Define refractory period (if not already defined)
refractory_period_ms = 2
refractory_samples = int(refractory_period_ms * fs / 1000)

for ch in range(num_channels_raster):
    signal_ch = trace_uV[ch, :].copy()

    # Preprocess - NO notch filter
    signal_ch = signal.detrend(signal_ch, type='constant')
    # No signal.sosfiltfilt(sos_notch, signal_ch) - removed notch filter

    # Spike detection
    threshold_ch = -4 * np.std(signal_ch)
    spike_indices_ch = np.where(signal_ch < threshold_ch)[0]

    # Apply refractory period
    if len(spike_indices_ch) > 0:
        true_indices_ch = [spike_indices_ch[0]]
        for idx in spike_indices_ch[1:]:
            if idx - true_indices_ch[-1] > refractory_samples:
                true_indices_ch.append(idx)
        spike_times_ch = np.array(true_indices_ch) / fs
    else:
        spike_times_ch = np.array([])

    spike_times_all.append(spike_times_ch)

    if (ch + 1) % 50 == 0 or ch == num_channels_raster - 1:
        print(f'  ... done {ch + 1}/{num_channels_raster}')

# Plot raster for all channels
plt.figure(figsize=(14, 10))

# Create raster plot
for ch in range(num_channels_raster):
    if len(spike_times_all[ch]) > 0:
        plt.plot(spike_times_all[ch], np.ones_like(spike_times_all[ch]) * (ch + 1),
                 'k.', markersize=3, alpha=0.7)

plt.gca().invert_yaxis()  # Reverse Y-axis so Ch 1 is at bottom
plt.xlabel('Time (s)')
plt.ylabel('Channel')
plt.title(f'Spike Raster Plot - First {num_channels_raster} Channels (No Notch Filter)')
plt.grid(True, alpha=0.3)

# Set y-ticks
yticks = np.arange(1, num_channels_raster + 1, 50)
plt.yticks(yticks, [str(i) for i in yticks])

plt.xlim([0, t[-1]])
plt.tight_layout()

full_path = os.path.join(save_folder, 'spike_raster_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

print('✅ Raster plot complete!')
# %% === 8. Single Spike Waveforms ===
if len(true_spike_indices) > 0:
    window_ms = 3
    window_samples = int(window_ms * fs / 1000)

    # Collect aligned spike waveforms
    aligned_spikes = []

    # Process first 10 spikes (or all if less than 10)
    n_spikes_to_plot = min(10, len(true_spike_indices))

    for i in range(n_spikes_to_plot):
        idx = true_spike_indices[i]

        # Check bounds
        if idx - window_samples >= 0 and idx + window_samples < len(signal_filtered_spike):
            # Extract snippet
            snippet = signal_filtered_spike[idx - window_samples:idx + window_samples + 1]

            # Find minimum within ±1 ms
            search_window_ms = 1
            search_samples = int(search_window_ms * fs / 1000)
            search_start = max(0, window_samples - search_samples)
            search_end = min(len(snippet), window_samples + search_samples + 1)

            search_segment = snippet[search_start:search_end]
            min_idx_local = np.argmin(search_segment)
            min_idx_global = search_start + min_idx_local

            # Align to minimum
            shift = window_samples - min_idx_global

            if shift >= 0:
                aligned = np.zeros(2 * window_samples + 1)
                aligned[:len(snippet) - shift] = snippet[shift:]
            else:
                aligned = np.zeros(2 * window_samples + 1)
                aligned[-shift:] = snippet[:len(snippet) + shift]

            aligned_spikes.append(aligned)

    if aligned_spikes:
        aligned_spikes = np.array(aligned_spikes)

        # Time vector in ms
        t_wave = np.arange(-window_samples, window_samples + 1) / fs * 1000

        # Plot individual spikes and average
        plt.figure(figsize=(12, 6))

        # Plot individual spikes
        for i in range(aligned_spikes.shape[0]):
            plt.plot(t_wave, aligned_spikes[i, :], 'b-', linewidth=0.5, alpha=0.5)

        # Plot average
        avg_spike = np.mean(aligned_spikes, axis=0)
        plt.plot(t_wave, avg_spike, 'r-', linewidth=3, label='Average')

        plt.xlabel('Time (ms)')
        plt.ylabel('Voltage (µV)')
        plt.title(f'First {n_spikes_to_plot} Spike Waveforms + Average (Channel {ch_spike + 1})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        full_path = os.path.join(save_folder, 'single_spike_c9.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Additional analysis: Spike width and amplitude
        spike_widths = []
        spike_amplitudes = []

        for spike in aligned_spikes:
            # Find peak (minimum) and zero crossings
            peak_idx = np.argmin(spike)
            peak_amplitude = spike[peak_idx]

            # Find width at half amplitude
            half_amplitude = peak_amplitude / 2
            left_idx = np.where(spike[:peak_idx] > half_amplitude)[0]
            right_idx = np.where(spike[peak_idx:] > half_amplitude)[0]

            if len(left_idx) > 0 and len(right_idx) > 0:
                width = (right_idx[0] + peak_idx - left_idx[-1]) / fs * 1000  # in ms
                spike_widths.append(width)
                spike_amplitudes.append(-peak_amplitude)  # Convert to positive

        if spike_widths:
            print(f'Average spike width: {np.mean(spike_widths):.2f} ± {np.std(spike_widths):.2f} ms')
            print(f'Average spike amplitude: {np.mean(spike_amplitudes):.2f} ± {np.std(spike_amplitudes):.2f} µV')

            # Plot spike statistics
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            axes[0].hist(spike_widths, bins=20, edgecolor='black', alpha=0.7)
            axes[0].set_xlabel('Spike Width (ms)')
            axes[0].set_ylabel('Count')
            axes[0].set_title('Spike Width Distribution')
            axes[0].grid(True, alpha=0.3)

            axes[1].hist(spike_amplitudes, bins=20, edgecolor='black', alpha=0.7)
            axes[1].set_xlabel('Spike Amplitude (µV)')
            axes[1].set_ylabel('Count')
            axes[1].set_title('Spike Amplitude Distribution')
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            full_path = os.path.join(save_folder, 'spike_statistics_c9.png')
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            plt.show()

print('✅ All analyses complete!')

# Save analysis results
analysis_results = {
    'spike_times_all': spike_times_all,
    'theta_power_per_ch': theta_power_per_ch if 'theta_power_per_ch' in locals() else None,
    'Pxx_all_bp': Pxx_all_bp,
    'freqs_psd': freqs_psd,
    'aligned_spikes': aligned_spikes if 'aligned_spikes' in locals() else None,
    'spike_statistics': {
        'widths': spike_widths if 'spike_widths' in locals() else [],
        'amplitudes': spike_amplitudes if 'spike_amplitudes' in locals() else []
    }
}

# %% AVERAGE SPIKE SHAPE ACROSS MULTIPLE CHANNELS
# Load from HDF5 instead of .mat — using your existing variable `output_file`


h5_file_path = output_file.replace('.mat', '.h5')
with h5py.File(h5_file_path, 'r') as f_load:
    trace_uV = f_load['trace_uV'][:]
    fs = f_load.attrs['fs']

num_channels = 1000
ch_list = list(range(num_channels))  # 0-based indexing

# Filter design (same as before - bandpass 300-2000 Hz)
b_bp_avg, a_bp_avg = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

# Spike extraction settings
window_ms = 3
window_samples = int(window_ms * fs / 1000)
t_wave = np.arange(-window_samples, window_samples + 1) / fs * 1000

max_spikes_per_ch = 5  # limit to reduce memory
all_snippets = []  # will grow — but controlled

print(f'Extracting spikes from {len(ch_list)} channels...')

for ch_idx, ch in enumerate(ch_list):
    # Load and preprocess
    signal_raw = trace_uV[ch, :].copy()
    signal_processed = signal.detrend(signal_raw, type='constant')
    signal_processed = signal.filtfilt(b_bp_avg, a_bp_avg, signal_processed)

    # Detect spikes
    threshold = -5 * np.std(signal_processed)
    spike_indices = np.where(signal_processed < threshold)[0]

    if len(spike_indices) == 0:
        continue

    # Enforce refractory period (2 ms)
    refractory_samples = int(2 * fs / 1000)
    true_spikes = [spike_indices[0]]

    for idx in spike_indices[1:]:
        if idx - true_spikes[-1] > refractory_samples:
            true_spikes.append(idx)

    true_spikes = np.array(true_spikes)

    # Take up to max_spikes_per_ch (skip if too close to edge)
    n_use = min(max_spikes_per_ch, len(true_spikes))
    spikes_added = 0

    for i in range(n_use):
        idx = true_spikes[i]

        # Check bounds
        if idx <= window_samples or idx >= len(signal_processed) - window_samples:
            continue  # skip edge spikes

        # Extract snippet
        snippet = signal_processed[idx - window_samples:idx + window_samples + 1]

        # Align to peak in ±1.5 ms window
        search_samples = int(1.5 * fs / 1000)
        s_start = max(0, window_samples - search_samples)
        s_end = min(len(snippet), window_samples + search_samples + 1)

        search_segment = snippet[s_start:s_end]
        min_idx_local = np.argmin(search_segment)
        min_idx_global = s_start + min_idx_local

        # Re-align to center
        aligned = np.zeros(2 * window_samples + 1)
        shift = window_samples - min_idx_global  # Note: different calculation than MATLAB

        if shift >= 0:
            aligned[:len(snippet) - shift] = snippet[shift:]
        else:
            aligned[-shift:] = snippet[:len(snippet) + shift]

        all_snippets.append(aligned)
        spikes_added += 1

    if (ch + 1) % 50 == 0:
        print(f'  ... done channel {ch + 1} (added {spikes_added} spikes)')

# Compute grand average
if len(all_snippets) == 0:
    print('Error: No valid spikes found across channels.')
else:
    all_snippets_array = np.array(all_snippets)
    grand_avg = np.mean(all_snippets_array, axis=0)
    grand_sem = np.std(all_snippets_array, axis=0, ddof=1) / np.sqrt(len(all_snippets_array))

    # Plot grand average spike shape
    plt.figure(figsize=(10, 6))
    plt.plot(t_wave, grand_avg, 'b-', linewidth=2)
    plt.fill_between(t_wave,
                     grand_avg - grand_sem,
                     grand_avg + grand_sem,
                     color='b', alpha=0.2)
    plt.xlabel('Time (ms)')
    plt.ylabel('Voltage (µV)')
    plt.title(f'Grand Average Spike Shape — {len(ch_list)} Channels, {len(all_snippets_array)} Spikes')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.xlim([-2, 2])
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'average_spike_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()
    # Save average spike data
    spike_data = {
        't_wave': t_wave,
        'grand_avg': grand_avg,
        'grand_sem': grand_sem,
        'all_snippets': all_snippets_array,
        'n_channels': len(ch_list),
        'n_spikes': len(all_snippets_array)
    }

    np.save(os.path.join(save_folder, 'average_spike_data_c9.npy'), spike_data)
    print(f'Average spike data saved with {len(all_snippets_array)} spikes')

# %% INTERSPIKE INTERVAL (ISI) FOR ALL CHANNELS

if 'spike_times_all' not in locals():
    print("Computing spike times for ISI analysis...")
    spike_times_all = []
    num_channels_isi = 1000  # SAME

    # SAME filter
    b_bp, a_bp = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

    refractory_samples = int(2 * fs / 1000)
    align_samples = int(1.5 * fs / 1000)  # NEW: peak alignment window

    for ch in range(num_channels_isi):

        signal_raw = trace_uV[ch, :].copy()

        # 1. SAME detrend
        signal_ch = signal.detrend(signal_raw, type='constant')

        # 2. SAME bandpass
        signal_ch = signal.filtfilt(b_bp, a_bp, signal_ch)

        # ❗ FIX 1: SAME threshold as MATLAB
        threshold_ch = -5 * np.std(signal_ch)

        # SAME threshold crossings
        spike_indices_ch = np.where(signal_ch < threshold_ch)[0]

        # SAME refractory logic
        if len(spike_indices_ch) > 0:
            true_indices_ch = [spike_indices_ch[0]]
            for idx in spike_indices_ch[1:]:
                if idx - true_indices_ch[-1] > refractory_samples:
                    true_indices_ch.append(idx)

            # ❗ FIX 2: ALIGN TO LOCAL MINIMUM (MATLAB behavior)
            aligned_indices = []
            for idx in true_indices_ch:
                start = max(0, idx - align_samples)
                end = min(len(signal_ch), idx + align_samples)
                local_min = start + np.argmin(signal_ch[start:end])
                aligned_indices.append(local_min)

            spike_times_ch = np.array(aligned_indices) / fs
        else:
            spike_times_ch = np.array([])

        spike_times_all.append(spike_times_ch)

        if (ch + 1) % 20 == 0:
            print(f'  Channel {ch + 1}: {len(spike_times_ch)} spikes detected')


# Compute ISI for each channel
ISI_all = []
total_spikes = 0

print(f'\nComputing ISI for {len(spike_times_all)} channels...')

for ch_idx, spike_times_ch in enumerate(spike_times_all):
    if len(spike_times_ch) < 2:  # Need at least 2 spikes for ISI
        ISI_all.append(np.array([]))
    else:
        ISI_ch = np.diff(spike_times_ch) * 1000  # Convert to ms immediately
        ISI_all.append(ISI_ch)
        total_spikes += len(spike_times_ch)

        # Debug: Print stats for first few channels
        if ch_idx < 5 and len(ISI_ch) > 0:
            print(f'  Channel {ch_idx + 1}: {len(spike_times_ch)} spikes, '
                  f'ISI mean={np.mean(ISI_ch):.1f} ms, '
                  f'median={np.median(ISI_ch):.1f} ms')

print(f'✅ ISI computed. Total spikes: {total_spikes}')

# Combine all ISIs into one array
all_ISIs_ms = np.array([])  # Start empty

for ISI_ch in ISI_all:
    if len(ISI_ch) > 0:
        all_ISIs_ms = np.concatenate([all_ISIs_ms, ISI_ch])

print(f'Total ISIs: {len(all_ISIs_ms):,}')

# IMPORTANT: Apply the same filtering as MATLAB

all_ISIs_ms_clean = all_ISIs_ms[all_ISIs_ms <= 2000]

# Also apply lower bound like MATLAB does with log scale (xlim([1, 2000]))
# But for statistics, use the clean data
print(f'\nISI Statistics (0-2000 ms range):')
print(f'  Total ISIs in range: {len(all_ISIs_ms_clean):,}')
print(f'  ISIs > 2000 ms: {np.sum(all_ISIs_ms > 2000):,}')

# Compute statistics - SAME as MATLAB
mean_ISI = np.mean(all_ISIs_ms_clean)
median_ISI = np.median(all_ISIs_ms_clean)
std_ISI = np.std(all_ISIs_ms_clean)

print(f'\n📊 Final Statistics:')
print(f'  Mean: {mean_ISI:.1f} ms')
print(f'  Median: {median_ISI:.1f} ms')
print(f'  Std: {std_ISI:.1f} ms')
print(f'  Min: {np.min(all_ISIs_ms_clean):.1f} ms')
print(f'  Max: {np.max(all_ISIs_ms_clean):.1f} ms')
print(f'  25th percentile: {np.percentile(all_ISIs_ms_clean, 25):.1f} ms')
print(f'  75th percentile: {np.percentile(all_ISIs_ms_clean, 75):.1f} ms')

# Plot ISI Distribution - MATCH MATLAB FORMAT
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Linear scale (0-2000 ms) - MATCH MATLAB
axes[0].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Interspike Interval (ms)')
axes[0].set_ylabel('Count')
axes[0].set_title('Linear Scale')
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim([0, 2000])

# Add statistics text - MATCH MATLAB format
stats_text = f'Mean: {mean_ISI:.1f} ms\nMedian: {median_ISI:.1f} ms\nStd: {std_ISI:.1f} ms'
axes[0].text(0.95, 0.95, stats_text, transform=axes[0].transAxes,
             fontsize=10, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Plot 2: Log scale - MATCH MATLAB
axes[1].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
axes[1].set_xlabel('Interspike Interval (ms)')
axes[1].set_ylabel('Count')
axes[1].set_title('Log Scale (x-axis)')
axes[1].grid(True, alpha=0.3)
axes[1].set_xscale('log')
axes[1].set_xlim([1, 2000])  # Avoid log(0) - MATCH MATLAB xlim([1, 2000])

# Add statistics text to log scale plot too
axes[1].text(0.95, 0.95, stats_text, transform=axes[1].transAxes,
             fontsize=10, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()

# Save the figure
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

full_path = os.path.join(save_folder, 'all_isi_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
print(f'\nFigure saved to: {full_path}')
plt.show()

# %% Additional diagnostic plots
print("\n🔍 Additional Diagnostics:")
print(f"1. Percentage of ISIs < 50 ms (burst range): {100 * np.sum(all_ISIs_ms_clean < 50) / len(all_ISIs_ms_clean):.1f}%")
print(f"2. Percentage of ISIs < 100 ms: {100 * np.sum(all_ISIs_ms_clean < 100) / len(all_ISIs_ms_clean):.1f}%")
print(f"3. Percentage of ISIs > 500 ms: {100 * np.sum(all_ISIs_ms_clean > 500) / len(all_ISIs_ms_clean):.1f}%")

# Histogram of spike counts per channel
spike_counts = [len(st) for st in spike_times_all]
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.bar(range(1, len(spike_counts) + 1), spike_counts, color='gray', alpha=0.7)
ax2.set_xlabel('Channel')
ax2.set_ylabel('Spike Count')
ax2.set_title(f'Spike Counts per Channel (Total: {np.sum(spike_counts):,})')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"\n📈 Channel spike count statistics:")
print(f"   Mean spikes per channel: {np.mean(spike_counts):.1f}")
print(f"   Median spikes per channel: {np.median(spike_counts):.1f}")
print(f"   Channels with no spikes: {np.sum(np.array(spike_counts) == 0)}")
print(f"   Channels with < 10 spikes: {np.sum(np.array(spike_counts) < 10)}")

# %% CREATE A SEPARATE FIGURE FOR ADDITIONAL PLOTS
print("\n📊 Creating additional ISI plots...")

# Create a new figure for log-log and CDF plots
fig3, axes3 = plt.subplots(1, 3, figsize=(20, 6))

# Plot 1: Log scale (same as before but keep for reference)
axes3[0].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
axes3[0].set_xlabel('Interspike Interval (ms)')
axes3[0].set_ylabel('Count')
axes3[0].set_title('Log Scale (x-axis)')
axes3[0].grid(True, alpha=0.3)
axes3[0].set_xscale('log')
axes3[0].set_xlim([1, 2000])

# Add statistics text
axes3[0].text(0.95, 0.95, stats_text, transform=axes3[0].transAxes,
              fontsize=10, verticalalignment='top',
              horizontalalignment='right',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Plot 2: Log-log scale
axes3[1].hist(all_ISIs_ms_clean, bins=200, color='g', edgecolor='black', alpha=0.7)
axes3[1].set_xlabel('Interspike Interval (ms)')
axes3[1].set_ylabel('Count')
axes3[1].set_title('Log-Log Scale')
axes3[1].grid(True, alpha=0.3)
axes3[1].set_xscale('log')
axes3[1].set_yscale('log')
axes3[1].set_xlim([1, 2000])

# Plot 3: Cumulative distribution
sorted_isi = np.sort(all_ISIs_ms_clean)
cumulative = np.arange(1, len(sorted_isi) + 1) / len(sorted_isi)
axes3[2].plot(sorted_isi, cumulative, 'r-', linewidth=2)
axes3[2].set_xlabel('Interspike Interval (ms)')
axes3[2].set_ylabel('Cumulative Probability')
axes3[2].set_title('Cumulative Distribution')
axes3[2].grid(True, alpha=0.3)
axes3[2].set_xlim([0, 2000])
axes3[2].set_ylim([0, 1])

# Add vertical line at median
axes3[2].axvline(x=median_ISI, color='k', linestyle='--', alpha=0.5)
axes3[2].text(median_ISI * 1.1, 0.5, f'Median: {median_ISI:.1f} ms',
              rotation=90, verticalalignment='center')

# Also add line at 50 ms (burst threshold)
axes3[2].axvline(x=50, color='b', linestyle='--', alpha=0.5)
axes3[2].text(55, 0.2, '50 ms', rotation=90, verticalalignment='center')

plt.tight_layout()

# Save the additional figure
full_path = os.path.join(save_folder, 'ISI_dist_c9_additional.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
print(f'Additional figure saved to: {full_path}')
plt.show()
# Plot 2: Combined linear and log scale
plt.figure(figsize=(14, 6))

# Linear scale
plt.subplot(1, 2, 1)
plt.hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
plt.xlabel('Interspike Interval (ms)')
plt.ylabel('Count')
plt.title('Linear Scale')
plt.grid(True, alpha=0.3)
plt.xlim([0, 2000])
plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
         fontsize=10, verticalalignment='top',
         horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Log scale (x only)
plt.subplot(1, 2, 2)
plt.hist(all_ISIs_ms_clean, bins=200, color='g', edgecolor='black', alpha=0.7)
plt.xlabel('Interspike Interval (ms)')
plt.ylabel('Count')
plt.title('Log Scale (x-axis)')
plt.grid(True, alpha=0.3)
plt.xscale('log')
plt.xlim([10, 2000])
plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
         fontsize=10, verticalalignment='top',
         horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
full_path = os.path.join(save_folder, 'all_isi_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# %% Fit exponential distribution to ISI data
data = all_ISIs_ms_clean

# 1. Create histogram (as probability density)
num_bins = 100
counts, edges = np.histogram(data, bins=num_bins, density=True)
bin_centers = (edges[:-1] + edges[1:]) / 2

# 2. Fit exponential distribution: f(x) = λ * exp(-λ * x)
# MLE estimate of λ = 1 / mean(ISI)
lambda_hat = 1 / np.mean(data)

# Evaluate fitted PDF at bin centers
fitted_pdf_exp = lambda_hat * np.exp(-lambda_hat * bin_centers)

# 3. Compute R² between empirical and fitted PDF
SS_res = np.sum((counts - fitted_pdf_exp) ** 2)
SS_tot = np.sum((counts - np.mean(counts)) ** 2)
R_squared_exp = 1 - SS_res / SS_tot

# 4. Plot exponential fit
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.bar(bin_centers, counts, width=bin_centers[1] - bin_centers[0],
        color=[0.1, 0.1, 1], edgecolor='none', alpha=0.7)
plt.plot(bin_centers, fitted_pdf_exp, 'r--', linewidth=2)
plt.xlabel('Interspike Interval (ms)')
plt.ylabel('Probability Density')
plt.title(f'Exponential Fit — R² = {R_squared_exp:.3f}')
plt.grid(True, alpha=0.3)
plt.xlim([0, 2000])
plt.legend(['Empirical ISI', 'Exponential Fit'])

# 5. Fit gamma distribution
from scipy.stats import gamma

# Fit gamma distribution
params_gamma = gamma.fit(data, floc=0)  # force location parameter to 0
shape, loc, scale = params_gamma  # shape = k, scale = θ

# Evaluate fitted PDF
fitted_pdf_gamma = gamma.pdf(bin_centers, shape, loc=loc, scale=scale)

# Compute R² for gamma fit
SS_res_gamma = np.sum((counts - fitted_pdf_gamma) ** 2)
R_squared_gamma = 1 - SS_res_gamma / SS_tot

# Plot gamma fit
plt.subplot(1, 2, 2)
plt.bar(bin_centers, counts, width=bin_centers[1] - bin_centers[0],
        color=[0.1, 0.1, 1], edgecolor='none', alpha=0.7)
plt.plot(bin_centers, fitted_pdf_gamma, 'g--', linewidth=2)
plt.xlabel('Interspike Interval (ms)')
plt.ylabel('Probability Density')
plt.title(f'Gamma Fit — R² = {R_squared_gamma:.3f}\nShape = {shape:.2f}, Scale = {scale:.2f}')
plt.grid(True, alpha=0.3)
plt.xlim([0, 2000])
plt.legend(['Empirical ISI', 'Gamma Fit'])

plt.tight_layout()
full_path = os.path.join(save_folder, 'gamma_fit_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

print(f'Exponential Fit: λ = {lambda_hat:.4f}, R² = {R_squared_exp:.3f}')
print(f'Gamma Fit: Shape = {shape:.2f}, Scale = {scale:.2f}, R² = {R_squared_gamma:.3f}')

# %% BURST DETECTION FOR ALL CHANNELS
# Ensure trace_uV and fs are loaded (in case this block runs alone)
if 'trace_uV' not in locals():
    h5_file_path = output_file.replace('.mat', '.h5')
    with h5py.File(h5_file_path, 'r') as f_load:
        trace_uV = f_load['trace_uV'][:]
        fs = f_load.attrs['fs']

num_channels_burst = 80

# Burst criteria (in ms)
max_isi_in_burst_ms = 10  # max ISI between spikes in a burst
min_isi_around_burst_ms = 100  # min ISI before/after burst
min_spikes_per_burst = 2

# Preallocate results
burst_rates = np.zeros(num_channels_burst)  # bursts per second
spikes_per_burst = []
burst_durations = []

# Filter design for burst detection
b_bp_burst, a_bp_burst = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

print(f'Detecting bursts in {num_channels_burst} channels...')

for ch in range(num_channels_burst):
    # Load and preprocess signal
    signal_raw = trace_uV[ch, :].copy()
    signal_processed = signal.detrend(signal_raw, type='constant')
    signal_processed = signal.filtfilt(b_bp_burst, a_bp_burst, signal_processed)

    # Detect spikes
    threshold = -5 * np.std(signal_processed)
    spike_indices = np.where(signal_processed < threshold)[0]

    if len(spike_indices) < min_spikes_per_burst:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
        continue

    # Enforce refractory period (2 ms)
    refractory_samples = int(2 * fs / 1000)
    true_spike_indices = [spike_indices[0]]

    for idx in spike_indices[1:]:
        if idx - true_spike_indices[-1] > refractory_samples:
            true_spike_indices.append(idx)

    true_spike_indices = np.array(true_spike_indices)

    if len(true_spike_indices) < min_spikes_per_burst:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
        continue

    # Convert to time (seconds)
    spike_times = true_spike_indices / fs  # in seconds
    ISIs = np.diff(spike_times)  # in seconds

    # BURST DETECTION ALGORITHM
    # Step 1: Find ISIs that are SHORT (≤ max_isi_in_burst)
    short_isi = np.zeros(len(spike_times), dtype=bool)
    short_isi[:-1] = ISIs <= (max_isi_in_burst_ms / 1000)

    # Pad with False for edge detection
    short_isi_padded = np.concatenate([[False], short_isi, [False]])

    # Step 2: Find start/end of bursts (transitions)
    # burst_starts points to first spike in burst
    # burst_ends points to last spike in burst
    burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
    burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0] - 1

    # Validate bursts (pre/post quiet periods)
    valid_bursts = []
    valid_start_indices = []
    valid_end_indices = []

    for start_idx, end_idx in zip(burst_starts, burst_ends):
        # Convert to spike indices
        start_spike_idx = start_idx
        end_spike_idx = end_idx  # Note: burst_ends already adjusted

        n_spikes = end_spike_idx - start_spike_idx + 1
        if n_spikes < min_spikes_per_burst:
            continue

        # Check pre-burst ISI
        if start_spike_idx == 0:
            pre_isi_ok = True  # no spike before → assume quiet
        else:
            pre_isi = spike_times[start_spike_idx] - spike_times[start_spike_idx - 1]
            pre_isi_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

        # Check post-burst ISI
        if end_spike_idx == len(spike_times) - 1:
            post_isi_ok = True  # no spike after → assume quiet
        else:
            post_isi = spike_times[end_spike_idx + 1] - spike_times[end_spike_idx]
            post_isi_ok = (post_isi >= min_isi_around_burst_ms / 1000)

        if pre_isi_ok and post_isi_ok:
            valid_bursts.append((start_spike_idx, end_spike_idx))
            valid_start_indices.append(start_spike_idx)
            valid_end_indices.append(end_spike_idx)

    if len(valid_bursts) == 0:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
    else:
        # Compute metrics
        n_bursts = len(valid_bursts)
        total_time_sec = len(signal_processed) / fs
        burst_rates[ch] = n_bursts / total_time_sec  # bursts per second

        # Spikes per burst
        n_spikes_vec = []
        durations_vec = []

        for start_idx, end_idx in valid_bursts:
            n_spikes = end_idx - start_idx + 1
            duration_sec = spike_times[end_idx] - spike_times[start_idx]

            n_spikes_vec.append(n_spikes)
            durations_vec.append(duration_sec * 1000)  # convert to ms

        spikes_per_burst.append(n_spikes_vec)
        burst_durations.append(durations_vec)

    if (ch + 1) % 20 == 0 or ch == num_channels_burst - 1:
        print(f'  ... done channel {ch + 1}/{num_channels_burst}')

print('✅ Burst detection complete.')

# Calculate overall statistics
mean_burst_rate = np.nanmean(burst_rates[burst_rates > 0])
print(f'Mean burst rate (channels with bursts): {mean_burst_rate:.3f} bursts/sec')
print(f'Channels with bursts: {np.sum(burst_rates > 0)}/{num_channels_burst}')

# Plot burst rate per channel
plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.bar(range(1, num_channels_burst + 1), burst_rates, color=[0.2, 0.6, 0.8])
plt.xlabel('Channel')
plt.ylabel('Burst Rate (bursts/sec)')
plt.title('Burst Rate per Channel')
plt.grid(True, alpha=0.3)

# Histogram of burst rates
plt.subplot(2, 2, 2)
burst_rates_nonzero = burst_rates[burst_rates > 0]
plt.hist(burst_rates_nonzero, bins=20, color='orange', edgecolor='black', alpha=0.7)
plt.xlabel('Burst Rate (bursts/sec)')
plt.ylabel('Number of Channels')
plt.title(f'Burst Rate Distribution\n(Mean: {np.mean(burst_rates_nonzero):.3f} bursts/sec)')
plt.grid(True, alpha=0.3)

# Combine spikes per burst from all channels
all_spikes_per_burst = []
for spb in spikes_per_burst:
    all_spikes_per_burst.extend(spb)

if all_spikes_per_burst:
    all_spikes_per_burst = np.array(all_spikes_per_burst)
    mean_spikes_per_burst = np.mean(all_spikes_per_burst)
    print(f'Mean spikes per burst: {mean_spikes_per_burst:.2f}')

    plt.subplot(2, 2, 3)
    plt.hist(all_spikes_per_burst, bins=range(2, int(np.max(all_spikes_per_burst)) + 2),
             color='green', edgecolor='black', alpha=0.7)
    plt.xlabel('Spikes per Burst')
    plt.ylabel('Count')
    plt.title(f'Spikes per Burst Distribution\n(Mean: {mean_spikes_per_burst:.2f})')
    plt.grid(True, alpha=0.3)

# Combine burst durations from all channels
all_durations = []
for bd in burst_durations:
    all_durations.extend(bd)

if all_durations:
    all_durations = np.array(all_durations)

    plt.subplot(2, 2, 4)
    plt.hist(all_durations, bins=30, color='red', edgecolor='black', alpha=0.7)
    plt.xlabel('Burst Duration (ms)')
    plt.ylabel('Count')
    plt.title(f'Burst Duration Distribution\n(Mean: {np.mean(all_durations):.1f} ms)')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
full_path = os.path.join(save_folder, 'burst_rate_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# Additional burst duration plot
if len(all_durations) > 0:
    plt.figure(figsize=(10, 6))
    plt.hist(all_durations, bins=30, color='red', edgecolor='black', alpha=0.7)
    plt.xlabel('Burst Duration (ms)')
    plt.ylabel('Count')
    plt.title('Burst Duration Distribution')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'burst_duration_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Print burst statistics
    print(f'\nBurst Statistics:')
    print(f'  Total bursts detected: {len(all_durations)}')
    print(f'  Mean burst duration: {np.mean(all_durations):.1f} ± {np.std(all_durations):.1f} ms')
    print(f'  Median burst duration: {np.median(all_durations):.1f} ms')
    print(f'  Range: [{np.min(all_durations):.1f}, {np.max(all_durations):.1f}] ms')

# Save burst analysis results
burst_results = {
    'burst_rates': burst_rates,
    'spikes_per_burst': spikes_per_burst,
    'burst_durations': burst_durations,
    'all_spikes_per_burst': all_spikes_per_burst if 'all_spikes_per_burst' in locals() else [],
    'all_durations': all_durations if 'all_durations' in locals() else [],
    'mean_burst_rate': mean_burst_rate,
    'burst_criteria': {
        'max_isi_in_burst_ms': max_isi_in_burst_ms,
        'min_isi_around_burst_ms': min_isi_around_burst_ms,
        'min_spikes_per_burst': min_spikes_per_burst
    }
}

burst_file = os.path.join(save_folder, 'burst_analysis_results_c9.npy')
np.save(burst_file, burst_results, allow_pickle=True)
print(f'Burst analysis results saved to: {burst_file}')

print('\n✅ All analyses complete!')
# %% BURST DETECTION FOR ALL CHANNELS (updated parameters)

output_file = 'D:/temp_brw/trace_uV_cleaned.mat'
save_folder = 'D:/Segni files/figures and results'

# Load from HDF5 instead of .mat — using your existing output_file variable
h5_file_path = output_file.replace('.mat', '.h5')
with h5py.File(h5_file_path, 'r') as f_load:
    trace_uV = f_load['trace_uV'][:]
    fs = f_load.attrs['fs']

num_channels = trace_uV.shape[0]

# Burst criteria (in ms) - updated parameters
max_isi_in_burst_ms = 50  # max ISI between spikes in a burst
min_isi_around_burst_ms = 150  # min ISI before/after burst
min_spikes_per_burst = 2

# Preallocate results
burst_rates = np.zeros(num_channels)  # bursts per second
spikes_per_burst = []
burst_durations = []
spike_counts_all = np.zeros(num_channels)

# Filter design for burst detection
b_bp, a_bp = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

print(f'Detecting bursts in {num_channels} channels (updated parameters)...')

for ch in range(num_channels):
    # --- Load and preprocess signal ---
    signal_raw = trace_uV[ch, :].copy()
    signal_processed = signal.detrend(signal_raw, type='constant')
    signal_processed = signal.filtfilt(b_bp, a_bp, signal_processed)

    # --- Detect spikes ---
    threshold = -4 * np.std(signal_processed)
    spike_indices = np.where(signal_processed < threshold)[0]
    spike_counts_all[ch] = len(spike_indices)

    if len(spike_indices) < min_spikes_per_burst:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
        continue

    # Enforce refractory period (2 ms)
    refractory_samples = int(2 * fs / 1000)
    true_spike_indices = [spike_indices[0]]

    for idx in spike_indices[1:]:
        if idx - true_spike_indices[-1] > refractory_samples:
            true_spike_indices.append(idx)

    true_spike_indices = np.array(true_spike_indices)

    if len(true_spike_indices) < min_spikes_per_burst:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
        continue

    # Convert to time (seconds)
    spike_times = true_spike_indices / fs  # in seconds

    if len(spike_times) < 2:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
        continue

    ISIs = np.diff(spike_times)  # in seconds

    # BURST DETECTION ALGORITHM - FIXED VERSION
    # Step 1: Find ISIs that are SHORT (≤ max_isi_in_burst)
    short_isi = ISIs <= (max_isi_in_burst_ms / 1000)

    # Pad with False at both ends for edge detection
    short_isi_padded = np.concatenate([[False], short_isi, [False]])

    # Step 2: Find start/end of bursts (transitions)
    burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
    burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0]
    burst_ends = burst_ends - 1

    # Validate bursts (pre/post quiet periods)
    valid_bursts = []

    for b_idx in range(len(burst_starts)):
        start_idx = burst_starts[b_idx]  # index of first spike in burst
        end_idx = burst_ends[b_idx] + 1  # index of last spike in burst (inclusive)

        # Ensure indices are valid
        if start_idx > end_idx or end_idx >= len(spike_times):
            continue

        n_spikes = end_idx - start_idx + 1
        if n_spikes < min_spikes_per_burst:
            continue

        # Check pre-burst ISI
        if start_idx == 0:
            pre_isi_ok = True  # no spike before → assume quiet
        else:
            pre_isi = spike_times[start_idx] - spike_times[start_idx - 1]
            pre_isi_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

        # Check post-burst ISI
        if end_idx == len(spike_times) - 1:
            post_isi_ok = True  # no spike after → assume quiet
        else:
            post_isi = spike_times[end_idx + 1] - spike_times[end_idx]
            post_isi_ok = (post_isi >= min_isi_around_burst_ms / 1000)

        if pre_isi_ok and post_isi_ok:
            valid_bursts.append((start_idx, end_idx))

    if len(valid_bursts) == 0:
        burst_rates[ch] = 0
        spikes_per_burst.append([])
        burst_durations.append([])
    else:
        # Compute metrics
        n_bursts = len(valid_bursts)
        total_time_sec = len(signal_processed) / fs
        burst_rates[ch] = n_bursts / total_time_sec  # bursts per second

        # Spikes per burst and durations
        n_spikes_vec = []
        durations_vec = []

        for start_idx, end_idx in valid_bursts:
            n_spikes = end_idx - start_idx + 1
            duration_sec = spike_times[end_idx] - spike_times[start_idx]

            n_spikes_vec.append(n_spikes)
            durations_vec.append(duration_sec * 1000)  # convert to ms

        spikes_per_burst.append(n_spikes_vec)
        burst_durations.append(durations_vec)

    if (ch + 1) % 50 == 0 or ch == num_channels - 1:
        n_bursts_ch = len(spikes_per_burst[ch]) if ch < len(spikes_per_burst) and spikes_per_burst[ch] else 0
        print(f'  ... done channel {ch + 1} (spikes={int(spike_counts_all[ch])}, bursts={n_bursts_ch})')

print('✅ Burst detection complete.')

# Calculate overall statistics
burst_rates_nonzero = burst_rates[burst_rates > 0]
if len(burst_rates_nonzero) > 0:
    mean_burst_rate = np.mean(burst_rates_nonzero)
    print(f'Mean burst rate (channels with bursts): {mean_burst_rate:.3f} bursts/sec')
else:
    mean_burst_rate = 0
    print('No bursts detected in any channel')

print(f'Channels with bursts: {np.sum(burst_rates > 0)}/{num_channels}')

# Plot burst rate per channel
plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.bar(range(1, num_channels + 1), burst_rates, color=[0.2, 0.6, 0.8])
plt.xlabel('Channel')
plt.ylabel('Burst Rate (bursts/sec)')
plt.title('Burst Rate per Channel (Updated Params)')
plt.grid(True, alpha=0.3)

# Histogram of burst rates
plt.subplot(2, 2, 2)
if len(burst_rates_nonzero) > 0:
    plt.hist(burst_rates_nonzero, bins=20, color='orange', edgecolor='black', alpha=0.7)
    plt.xlabel('Burst Rate (bursts/sec)')
    plt.ylabel('Number of Channels')
    plt.title(f'Burst Rate Distribution\n(Mean: {np.mean(burst_rates_nonzero):.3f} bursts/sec)')
else:
    plt.text(0.5, 0.5, 'No bursts detected', horizontalalignment='center',
             verticalalignment='center', fontsize=12)
    plt.title('No Burst Data')
    # Add channel axis for consistency with MATLAB output
    plt.xticks([0, 25, 50, 75, 100, 125, 150, 175, 200])
plt.grid(True, alpha=0.3)

# Optional: Plot spike counts
plt.subplot(2, 2, 3)
plt.bar(range(1, num_channels + 1), spike_counts_all, color='gray', alpha=0.7)
plt.xlabel('Channel')
plt.ylabel('Spike Count')
plt.title('Spike Count per Channel')
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save the figure
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

full_path = os.path.join(save_folder, 'burstrate_2_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
print(f'Figure saved to: {full_path}')
plt.show()
# Combine spikes per burst from all channels
all_spikes_per_burst = []
for spb in spikes_per_burst:
    all_spikes_per_burst.extend(spb)

if all_spikes_per_burst:
    all_spikes_per_burst = np.array(all_spikes_per_burst)
    mean_spikes_per_burst = np.mean(all_spikes_per_burst)
    print(f'Mean spikes per burst: {mean_spikes_per_burst:.2f}')
else:
    print('No spikes per burst data available.')
    all_spikes_per_burst = np.array([])

# Combine burst durations from all channels
all_durations = []
for bd in burst_durations:
    all_durations.extend(bd)

if all_durations:
    all_durations = np.array(all_durations)

    # Plot burst duration distribution
    plt.figure(figsize=(10, 6))
    plt.hist(all_durations, bins=30, color='red', edgecolor='black', alpha=0.7)
    plt.xlabel('Burst Duration (ms)')
    plt.ylabel('Count')
    plt.title('Burst Duration Distribution')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'burstduration_2.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Print burst statistics
    print(f'\nBurst Statistics:')
    print(f'  Total bursts detected: {len(all_durations)}')
    print(f'  Mean burst duration: {np.mean(all_durations):.1f} ± {np.std(all_durations):.1f} ms')
    print(f'  Median burst duration: {np.median(all_durations):.1f} ms')
    print(f'  Range: [{np.min(all_durations):.1f}, {np.max(all_durations):.1f}] ms')
else:
    print('No burst duration data available.')

# %% Burst detection for organoid recordings - Robust defaults + diagnostics
print('\n' + '=' * 80)
print('Running burst detection with organoid-optimized parameters...')
print('=' * 80)

# Recommended starting parameters for spinal organoids
bp_low = 100  # try 100 Hz lower bound
bp_high = 3000  # or 2000 if you have HF noise

# Thresholding: choose either 'mad' or 'std'
threshold_method = 'mad'  # 'mad' or 'std'
mad_mult = 3.0  # multiplier for MAD (suggest 3-5; lower = more spikes)
std_mult = 3.0  # multiplier for std (if using std method)

# Burst criteria (ms) - organoid optimized
max_isi_in_burst_ms = 150  # try 100-300 for organoids
min_isi_around_burst_ms = 200  # pre/post quiet: 150-400
min_spikes_per_burst = 2

# refractory period to avoid double-detection (ms)
refractory_ms = 1.0  # can be 1-2 ms

# Diagnostics: choose one channel to inspect interactively
DIAG_CHANNEL = 49  # Python 0-based (channel 50 in MATLAB)
PLOT_DIAG = True

# Preallocate results for organoid detection
burst_rates_org = np.zeros(num_channels)
spikes_per_burst_org = []
burst_durations_org = []
spike_counts_org = np.zeros(num_channels)

print(f'\nDetecting bursts in {num_channels} channels with organoid parameters...')
print(f'Threshold method: {threshold_method}')
print(f'Bandpass filter: {bp_low}-{bp_high} Hz')
print(f'Burst criteria: max_isi={max_isi_in_burst_ms}ms, min_isi_around={min_isi_around_burst_ms}ms')

# Design bandpass filter for organoid detection
b_bp_org, a_bp_org = signal.butter(4, [bp_low, bp_high], btype='bandpass', fs=fs)

for ch in range(num_channels):
    # --- Load and preprocess signal ---
    signal_raw = trace_uV[ch, :].copy()
    # Don't name it 'signal' - use a different name like 'signal_data'
    signal_data = signal.detrend(signal_raw, type='constant')
    signal_data = signal.filtfilt(b_bp_org, a_bp_org, signal_data)  # Use scipy.signal.filtfilt

    # ---------- Threshold (robust MAD or std) ----------
    if threshold_method.lower() == 'mad':
        # median absolute deviation -> sigma approx = median(|x|)/0.6745
        sigma_est = np.median(np.abs(signal_data)) / 0.6745
        threshold = -mad_mult * sigma_est
    else:
        sigma_est = np.std(signal_data)
        threshold = -std_mult * sigma_est

    # Detect candidate negative crossings
    crossing = np.where(signal_data < threshold)[0]
    spike_counts_org[ch] = len(crossing)

    if len(crossing) == 0:
        burst_rates_org[ch] = 0
        spikes_per_burst_org.append([])
        burst_durations_org.append([])
        continue

    # Enforce refractory period
    refractory_samples = int(refractory_ms * fs / 1000)
    true_spike_indices = [crossing[0]]

    for idx in crossing[1:]:
        if idx - true_spike_indices[-1] > refractory_samples:
            true_spike_indices.append(idx)

    true_spike_indices = np.array(true_spike_indices)

    if len(true_spike_indices) < min_spikes_per_burst:
        burst_rates_org[ch] = 0
        spikes_per_burst_org.append([])
        burst_durations_org.append([])
        continue

    # Convert to time (sec)
    spike_times = true_spike_indices / fs
    ISIs = np.diff(spike_times)  # sec

    # Mark short ISIs (inside a burst)
    short_isi = np.zeros(len(spike_times), dtype=bool)
    short_isi[:-1] = ISIs <= (max_isi_in_burst_ms / 1000)
    short_isi_padded = np.concatenate([[False], short_isi, [False]])

    # Find transitions (burst start/ends)
    burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
    burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0] - 1

    # Validate bursts using pre/post quiet
    valid_bursts_idx = []
    burst_info = []

    for b in range(len(burst_starts)):
        s_idx = burst_starts[b]
        e_idx = burst_ends[b] + 1
        n_sp = e_idx - s_idx + 1

        if n_sp < min_spikes_per_burst:
            continue

        # Pre-ISI check
        if s_idx == 0:
            pre_ok = True
        else:
            pre_isi = spike_times[s_idx] - spike_times[s_idx - 1]
            pre_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

        # Post-ISI check
        if e_idx == len(spike_times) - 1:
            post_ok = True
        else:
            post_isi = spike_times[e_idx + 1] - spike_times[e_idx]
            post_ok = (post_isi >= min_isi_around_burst_ms / 1000)

        if pre_ok and post_ok:
            valid_bursts_idx.append(b)
            burst_info.append((s_idx, e_idx))

    if len(burst_info) == 0:
        burst_rates_org[ch] = 0
        spikes_per_burst_org.append([])
        burst_durations_org.append([])
    else:
        n_bursts = len(burst_info)
        total_time_sec = len(signal_data) / fs
        burst_rates_org[ch] = n_bursts / total_time_sec

        # Spikes per burst
        n_spikes_vec = []
        durations_vec = []

        for s_idx, e_idx in burst_info:
            n_spikes = e_idx - s_idx + 1
            duration_sec = spike_times[e_idx] - spike_times[s_idx]

            n_spikes_vec.append(n_spikes)
            durations_vec.append(duration_sec * 1000)  # convert to ms

        spikes_per_burst_org.append(n_spikes_vec)
        burst_durations_org.append(durations_vec)

    # Diagnostic prints every 50 channels
    if (ch + 1) % 50 == 0 or ch == num_channels - 1:
        n_bursts_ch = len(spikes_per_burst_org[ch]) if spikes_per_burst_org[ch] else 0
        print(f'  ... done channel {ch + 1} (spikes={int(spike_counts_org[ch])}, bursts={n_bursts_ch})')

    # ---------- Plot diagnostics for one channel if requested ----------
    if PLOT_DIAG and ch == DIAG_CHANNEL:
        t_plot = np.arange(len(signal_data)) / fs

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        fig.suptitle(f'Channel {ch + 1} Diagnostics (Organoid Parameters)', fontsize=14)

        # Subplot 1: Filtered signal with threshold and spikes
        axes[0].plot(t_plot, signal_data, linewidth=0.5)
        axes[0].axhline(y=threshold, color='r', linestyle='--', linewidth=1.2)
        if len(true_spike_indices) > 0:
            axes[0].scatter(true_spike_indices / fs, signal_data[true_spike_indices],
                            s=20, c='k', marker='o')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('µV (filtered)')
        axes[0].set_title(f'Ch {ch + 1}: threshold={threshold:.3g}, spikes={spike_counts_org[ch]}')
        axes[0].grid(True, alpha=0.3)

        # Subplot 2: ISI histogram
        axes[1].set_position([0.125, 0.35, 0.775, 0.2])  # Adjust position

        if len(spike_times) > 1:
            # Plot ISI scatter
            axes[1].plot(spike_times[:min(200, len(spike_times))],
                         signal_data[true_spike_indices[:min(200, len(true_spike_indices))]],
                         'bo', markersize=4)

            # Plot ISI histogram on secondary axis
            ax2 = axes[1].twinx()
            ax2.hist(ISIs * 1000, bins=50, alpha=0.5, color='orange')
            ax2.set_ylabel('Count', color='orange')
            ax2.tick_params(axis='y', labelcolor='orange')

        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Amplitude (µV)', color='b')
        axes[1].set_title('Spike Times and ISI Distribution')
        axes[1].grid(True, alpha=0.3)

        # Subplot 3: Zoom on first burst (if exists)
        axes[2].set_position([0.125, 0.05, 0.775, 0.2])  # Adjust position

        if len(burst_info) > 0:
            first_burst = burst_info[0]
            burst_time_range = [
                spike_times[first_burst[0]] - 0.1,
                spike_times[first_burst[1]] + 0.1
            ]

            idx_range = [
                max(0, int(burst_time_range[0] * fs)),
                min(len(signal_data), int(burst_time_range[1] * fs))
            ]

            tt = np.arange(idx_range[0], idx_range[1]) / fs
            axes[2].plot(tt, signal_data[idx_range[0]:idx_range[1]], linewidth=0.5)

            # Mark spikes in the burst
            burst_spike_indices = true_spike_indices[first_burst[0]:first_burst[1] + 1]
            axes[2].scatter(burst_spike_indices / fs, signal_data[burst_spike_indices],
                            s=50, c='r', marker='o', zorder=5)

            axes[2].set_xlabel('Time (s)')
            axes[2].set_ylabel('µV')
            axes[2].set_title(f'Zoom on First Burst ({first_burst[1] - first_burst[0] + 1} spikes)')
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].text(0.5, 0.5, 'No bursts detected',
                         horizontalalignment='center', verticalalignment='center',
                         transform=axes[2].transAxes, fontsize=12)
            axes[2].set_title('No Bursts Detected')

        plt.tight_layout()
        full_path = os.path.join(save_folder, 'zoom_first_burst_c9.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

print('\n✅ Organoid burst detection complete.')

# Calculate overall statistics for organoid detection
mean_burst_rate_org = np.nanmean(burst_rates_org[burst_rates_org > 0])
channels_with_bursts_org = np.sum(burst_rates_org > 0)

print(f'Mean burst rate (organoid params): {mean_burst_rate_org:.4f} bursts/sec')
print(f'Channels with bursts (organoid params): {channels_with_bursts_org}/{num_channels}')

# Plot burst rate per channel (organoid parameters)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.bar(range(1, num_channels + 1), burst_rates_org, color=[0.2, 0.8, 0.4])
plt.xlabel('Channel')
plt.ylabel('Burst Rate (bursts/sec)')
plt.title(f'Burst Rate per Channel (Organoid Params)\nMean: {mean_burst_rate_org:.4f} bursts/sec')
plt.grid(True, alpha=0.3)

# Compare with previous detection method
plt.subplot(1, 2, 2)
x = np.arange(num_channels)
width = 0.35

plt.bar(x - width / 2, burst_rates, width, label='Standard Params', color=[0.2, 0.6, 0.8])
plt.bar(x + width / 2, burst_rates_org, width, label='Organoid Params', color=[0.2, 0.8, 0.4])
plt.xlabel('Channel')
plt.ylabel('Burst Rate (bursts/sec)')
plt.title('Comparison of Burst Detection Methods')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
full_path = os.path.join(save_folder, 'burst_per_channel_c9.png')
plt.savefig(full_path, dpi=300, bbox_inches='tight')
plt.show()

# Safely concatenate spikes_per_burst_org
spikes_col_org = []
for spb in spikes_per_burst_org:
    if len(spb) > 0:
        spikes_col_org.extend(spb)

if len(spikes_col_org) > 0:
    all_spikes_per_burst_org = np.array(spikes_col_org)
    mean_spikes_per_burst_org = np.mean(all_spikes_per_burst_org)
    print(f'Mean spikes per burst (organoid): {mean_spikes_per_burst_org:.2f}')
else:
    all_spikes_per_burst_org = np.array([])
    mean_spikes_per_burst_org = 0
    print('No bursts detected with organoid parameters.')

# Safely concatenate burst_durations_org
durations_col_org = []
for bd in burst_durations_org:
    if len(bd) > 0:
        durations_col_org.extend(bd)

if len(durations_col_org) > 0:
    all_durations_org = np.array(durations_col_org)

    # Plot burst duration distribution (organoid)
    plt.figure(figsize=(10, 6))
    plt.hist(all_durations_org, bins=30, color='purple', edgecolor='black', alpha=0.7)
    plt.xlabel('Burst Duration (ms)')
    plt.ylabel('Count')
    plt.title('Burst Duration Distribution (Organoid Params)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'burstduration_2_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Print organoid burst statistics
    print(f'\nOrganoid Burst Statistics:')
    print(f'  Total bursts detected: {len(all_durations_org)}')
    print(f'  Mean burst duration: {np.mean(all_durations_org):.1f} ± {np.std(all_durations_org):.1f} ms')
    print(f'  Median burst duration: {np.median(all_durations_org):.1f} ms')
    print(f'  Range: [{np.min(all_durations_org):.1f}, {np.max(all_durations_org):.1f}] ms')
else:
    all_durations_org = np.array([])
    print('No burst duration data available for organoid parameters.')

# Save comprehensive burst analysis results
burst_comparison_results = {
    'standard_params': {
        'burst_rates': burst_rates,
        'spikes_per_burst': spikes_per_burst,
        'burst_durations': burst_durations,
        'all_spikes_per_burst': all_spikes_per_burst,
        'all_durations': all_durations,
        'mean_burst_rate': mean_burst_rate,
        'params': {
            'max_isi_in_burst_ms': 50,
            'min_isi_around_burst_ms': 150,
            'min_spikes_per_burst': 2,
            'threshold_mult': 4,
            'bandpass': [300, 2000]
        }
    },
    'organoid_params': {
        'burst_rates': burst_rates_org,
        'spikes_per_burst': spikes_per_burst_org,
        'burst_durations': burst_durations_org,
        'all_spikes_per_burst': all_spikes_per_burst_org,
        'all_durations': all_durations_org,
        'mean_burst_rate': mean_burst_rate_org,
        'params': {
            'bp_low': bp_low,
            'bp_high': bp_high,
            'threshold_method': threshold_method,
            'mad_mult': mad_mult,
            'std_mult': std_mult,
            'max_isi_in_burst_ms': max_isi_in_burst_ms,
            'min_isi_around_burst_ms': min_isi_around_burst_ms,
            'min_spikes_per_burst': min_spikes_per_burst,
            'refractory_ms': refractory_ms
        }
    },
    'spike_counts': {
        'standard': spike_counts_all,
        'organoid': spike_counts_org
    }
}

comparison_file = os.path.join(save_folder, 'burst_comparison_results_c9.npy')
np.save(comparison_file, burst_comparison_results, allow_pickle=True)
print(f'\nBurst comparison results saved to: {comparison_file}')

# Summary comparison
print('\n' + '=' * 80)
print('SUMMARY COMPARISON')
print('=' * 80)
print(f'Standard Parameters:')
print(f'  Channels with bursts: {np.sum(burst_rates > 0)}/{num_channels}')
print(f'  Mean burst rate: {mean_burst_rate:.4f} bursts/sec')
print(f'  Mean spikes per burst: {mean_spikes_per_burst:.2f}' if len(
    all_spikes_per_burst) > 0 else '  No bursts detected')

print(f'\nOrganoid Parameters:')
print(f'  Channels with bursts: {channels_with_bursts_org}/{num_channels}')
print(f'  Mean burst rate: {mean_burst_rate_org:.4f} bursts/sec')
print(f'  Mean spikes per burst: {mean_spikes_per_burst_org:.2f}' if len(
    all_spikes_per_burst_org) > 0 else '  No bursts detected')

print('\n✅ All burst detection analyses complete!')