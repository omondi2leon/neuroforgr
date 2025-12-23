import { useState } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { Brain, Zap, Activity, Download, Play, HelpCircle, Book, Code } from 'lucide-react';
import './index.css'

// Tooltip Component
const InfoTooltip = ({ children, content }) => {
  const [show, setShow] = useState(false);

  return (
    <div style={{ position: 'relative', display: 'inline-block' }}>
      <span
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        className="tooltip-trigger"
      >
        {children}
        <HelpCircle size={14} style={{ color: 'var(--text-muted)' }} />
      </span>
      {show && (
        <div className="tooltip-content">
          {content}
          <div style={{
            position: 'absolute',
            top: '100%',
            left: '50%',
            transform: 'translateX(-50%)',
            width: 0,
            height: 0,
            borderLeft: '6px solid transparent',
            borderRight: '6px solid transparent',
            borderTop: '6px solid var(--border)'
          }} />
        </div>
      )}
    </div>
  );
};

function App() {
  const [data, setData] = useState([]);
  const [isTraining, setIsTraining] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [memoryBeta, setMemoryBeta] = useState(0.95);
  const [stabilityMode, setStabilityMode] = useState(true);
  const [activeTab, setActiveTab] = useState('data'); // 'data', 'train', or 'deploy'
  const [datasetInfo, setDatasetInfo] = useState(null); // Store uploaded dataset info
  const [uploadStatus, setUploadStatus] = useState(''); // Upload status message

  // Dataset upload handler
  const handleDatasetUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setUploadStatus('Uploading...');

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/api/upload-dataset', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || 'Upload failed');
      }

      const result = await response.json();
      setDatasetInfo(result.stats);
      setUploadStatus(`✅ ${result.message}`);

      // Clear status after 3 seconds
      setTimeout(() => setUploadStatus(''), 3000);
    } catch (error) {
      setUploadStatus(`❌ ${error.message}`);
      setTimeout(() => setUploadStatus(''), 5000);
    }
  };

  // API Integration
  const startTraining = () => {
    setIsTraining(true);
    setData([]);
    setEpoch(0);

    const ws = new WebSocket('ws://localhost:8000/api/ws/train');

    ws.onopen = () => {
      ws.send(JSON.stringify({
        memoryBeta,
        stabilityMode
      }));
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.status === "DONE") {
        setIsTraining(false);
        ws.close();
        return;
      }

      if (msg.vis_neuron && msg.vis_astrocyte) {
        const formatted = msg.vis_neuron.map((val, i) => ({
          index: i,
          neuron: val,
          astrocyte: msg.vis_astrocyte[i]
        }));
        setData(formatted);
        setEpoch(msg.epoch);
      }
    };

    ws.onerror = (e) => {
      console.error("WS Error", e);
      setIsTraining(false);
      alert("Connection to Backend Failed. Is the server running?");
    };
  };

  const handleTrain = () => {
    startTraining();
  };

  const handleExport = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/export');
      if (!res.ok) throw new Error("Export failed");
      const text = await res.text();

      // Trigger Download
      const blob = new Blob([text], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'ngn_model.h';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (e) {
      alert("Export failed: " + e.message);
    }
  };

  return (
    <>
      <header className="app-header">
        <h1>
          <Brain style={{ display: 'inline', marginRight: '10px', verticalAlign: 'middle' }} size={36} aria-hidden="true" />
          NeuroForgr
        </h1>
        <p className="app-subtitle">
          Train ultra-lightweight AI models with brain-inspired astrocyte dynamics
        </p>
      </header>

      {/* Tabs */}
      <nav className="tabs" role="tablist" aria-label="Main navigation">
        <button
          role="tab"
          aria-selected={activeTab === 'data'}
          aria-controls="data-panel"
          className={`tab ${activeTab === 'data' ? 'active' : ''}`}
          onClick={() => setActiveTab('data')}
        >
          <Activity size={18} aria-hidden="true" />
          Training Data
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'train'}
          aria-controls="training-panel"
          className={`tab ${activeTab === 'train' ? 'active' : ''}`}
          onClick={() => setActiveTab('train')}
        >
          <Zap size={18} aria-hidden="true" />
          Training Studio
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'deploy'}
          aria-controls="deployment-panel"
          className={`tab ${activeTab === 'deploy' ? 'active' : ''}`}
          onClick={() => setActiveTab('deploy')}
        >
          <Code size={18} aria-hidden="true" />
          Deployment Guide
        </button>
      </nav>

      {activeTab === 'data' ? (
        <div id="data-panel" role="tabpanel" aria-labelledby="data-tab">
          <DatasetGuide
            datasetInfo={datasetInfo}
            uploadStatus={uploadStatus}
            onUpload={handleDatasetUpload}
          />
        </div>
      ) : activeTab === 'train' ? (
        <div id="training-panel" role="tabpanel" aria-labelledby="training-tab" className="container">
          {/* Sidebar */}
          <aside className="sidebar" aria-label="Training controls">
            <div className="control-group">
              <InfoTooltip content="Controls how long the AI 'remembers' what it just saw. Slide LEFT for quick reactions (like a jumpy guard dog). Slide RIGHT to smooth out noise (like a wise old dog that only reacts to real threats). Sweet spot: 0.95 for most applications.">
                <label htmlFor="memory-slider" className="label">
                  <Zap size={16} aria-hidden="true" /> Astrocyte Memory (β)
                </label>
              </InfoTooltip>
              <div className="slider-value" aria-live="polite">{memoryBeta.toFixed(2)}</div>
              <input
                id="memory-slider"
                type="range"
                min="0.5" max="0.99" step="0.01"
                value={memoryBeta}
                onChange={e => setMemoryBeta(parseFloat(e.target.value))}
                aria-label="Astrocyte memory beta value"
              />
              <div className="slider-labels" aria-hidden="true">
                <span>Instant</span>
                <span>Lingering</span>
              </div>
            </div>

            <div className="control-group">
              <InfoTooltip content="Safety limiter that keeps the math from going crazy. Like a rev limiter on a car engine. Always keep this ON unless you're an expert. OFF may produce nonsense results.">
                <label className="label">
                  <Activity size={16} aria-hidden="true" /> Stability Constraint
                </label>
              </InfoTooltip>
              <div className="toggle-group" role="group" aria-label="Stability constraint toggle">
                <button
                  className={`toggle-btn ${stabilityMode ? 'active' : ''}`}
                  onClick={() => setStabilityMode(true)}
                  aria-pressed={stabilityMode}
                >
                  On
                </button>
                <button
                  className={`toggle-btn ${!stabilityMode ? 'active' : ''}`}
                  onClick={() => setStabilityMode(false)}
                  aria-pressed={!stabilityMode}
                >
                  Off
                </button>
              </div>
            </div>

            <div style={{ marginTop: 'auto', display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
              <button className="btn-primary" onClick={handleTrain} disabled={isTraining} aria-busy={isTraining}>
                {isTraining ? 'Training...' : <><Play size={18} aria-hidden="true" /> Start Calibration</>}
              </button>
              <button className="btn-success" onClick={handleExport} disabled={isTraining}>
                <Download size={18} aria-hidden="true" /> Export C++ Library
              </button>
            </div>
          </aside>

          {/* Main Content */}
          <main className="main-content">
            {/* Stats */}
            <section className="stat-grid" aria-label="Training statistics">
              <div className="stat-card">
                <div className="stat-label">Current Epoch</div>
                <div className="stat-value" aria-live="polite">{epoch}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Model Size</div>
                <div className="stat-value">&lt;100KB</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Parameters</div>
                <div className="stat-value">~17K</div>
              </div>
            </section>

            {/* Chart */}
            <section className="card">
              <div className="card-header">
                <InfoTooltip content="Watch the AI learn in real-time! MAGENTA line = raw noisy signal (what the AI sees). CYAN line = smooth calcium wave (what the AI uses to decide). The magic: cyan stays smooth even when magenta jumps around!">
                  <h3>Live Reaction View</h3>
                </InfoTooltip>
              </div>
              <div className="card-content">
                <div className="chart-container" role="img" aria-label="Training visualization chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis dataKey="index" hide />
                      <YAxis domain={[-2, 2]} />
                      <Tooltip contentStyle={{ background: 'var(--white)', borderColor: 'var(--border)', borderRadius: '12px' }} />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="neuron"
                        stroke="#f472b6"
                        strokeWidth={2}
                        dot={false}
                        name="Neuron (Fast/Noisy)"
                        animationDuration={0}
                      />
                      <Line
                        type="monotone"
                        dataKey="astrocyte"
                        stroke="#22d3ee"
                        strokeWidth={3}
                        dot={false}
                        name="Astrocyte (Ca²⁺ Wave)"
                        animationDuration={0}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                {data.length === 0 && !isTraining && (
                  <div className="empty-state">
                    Click "Start Calibration" to begin training and watch the astrocyte dynamics in real-time.
                  </div>
                )}
              </div>
            </section>
          </main>
        </div>
      ) : (
        <div id="deployment-panel" role="tabpanel" aria-labelledby="deployment-tab">
          <DeploymentGuide />
        </div>
      )}
    </>
  )
}

// Dataset Guide Component
function DatasetGuide({ datasetInfo, uploadStatus, onUpload }) {
  const [activeSection, setActiveSection] = useState('collect'); // 'collect', 'format', 'upload'

  return (
    <div style={{ maxWidth: '1000px', margin: '0 auto' }}>
      <div className="card">
        <div className="card-header">
          <h2><Activity size={24} style={{ verticalAlign: 'middle', marginRight: '8px' }} aria-hidden="true" />Prepare Your Training Data</h2>
          <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
            Upload your own sensor data or use our synthetic dataset for testing
          </p>
        </div>

        {/* Section Navigation */}
        <div style={{ borderBottom: '1px solid var(--border)', padding: '0 var(--space-4)' }}>
          <div style={{ display: 'flex', gap: 'var(--space-3)', overflowX: 'auto' }}>
            <button
              onClick={() => setActiveSection('collect')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeSection === 'collect' ? 'var(--black)' : 'transparent'}`,
                color: activeSection === 'collect' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              1. Collect Data
            </button>
            <button
              onClick={() => setActiveSection('format')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeSection === 'format' ? 'var(--black)' : 'transparent'}`,
                color: activeSection === 'format' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              2. Format Guide
            </button>
            <button
              onClick={() => setActiveSection('upload')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeSection === 'upload' ? 'var(--black)' : 'transparent'}`,
                color: activeSection === 'upload' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              3. Upload Dataset
            </button>
          </div>
        </div>

        <div className="card-content" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>

          {/* Upload Section */}
          {activeSection === 'upload' && (
            <>
              <section>
                <h3>📤 Upload Your Dataset</h3>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
                  Have sensor data ready? Upload it here to train your AI model.
                </p>
              </section>

              <div style={{
                background: 'var(--brand-yellow)',
                padding: 'var(--space-5)',
                borderRadius: '20px',
                textAlign: 'center'
              }}>
                <input
                  type="file"
                  accept=".csv"
                  onChange={onUpload}
                  style={{ display: 'none' }}
                  id="dataset-upload-main"
                />
                <label
                  htmlFor="dataset-upload-main"
                  style={{
                    display: 'inline-block',
                    padding: 'var(--space-4)',
                    background: 'var(--white)',
                    borderRadius: '12px',
                    cursor: 'pointer',
                    fontSize: '1.125rem',
                    fontWeight: 600,
                    border: '3px dashed var(--black)',
                    transition: 'all 0.2s',
                    minWidth: '300px'
                  }}
                >
                  {datasetInfo ? '✅ Dataset Loaded - Click to Replace' : '📁 Click to Upload CSV File'}
                </label>

                {uploadStatus && (
                  <div style={{
                    marginTop: 'var(--space-3)',
                    fontSize: '1rem',
                    fontWeight: 500,
                    color: uploadStatus.startsWith('✅') ? 'var(--success)' : 'var(--error)'
                  }}>
                    {uploadStatus}
                  </div>
                )}
              </div>

              {datasetInfo && (
                <div style={{
                  background: 'rgba(152,232,186,0.2)',
                  padding: 'var(--space-4)',
                  borderRadius: '20px',
                  border: '2px solid var(--brand-green)'
                }}>
                  <h4 style={{ marginBottom: 'var(--space-2)' }}>✅ Dataset Loaded Successfully!</h4>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 'var(--space-3)' }}>
                    <div style={{ background: 'var(--white)', padding: 'var(--space-3)', borderRadius: '12px' }}>
                      <div className="label">Total Samples</div>
                      <div style={{ fontSize: '2rem', fontWeight: 700 }}>{datasetInfo.total_samples}</div>
                    </div>
                    <div style={{ background: 'var(--white)', padding: 'var(--space-3)', borderRadius: '12px' }}>
                      <div className="label">Class 0</div>
                      <div style={{ fontSize: '2rem', fontWeight: 700 }}>{datasetInfo.class_0_samples}</div>
                    </div>
                    <div style={{ background: 'var(--white)', padding: 'var(--space-3)', borderRadius: '12px' }}>
                      <div className="label">Class 1</div>
                      <div style={{ fontSize: '2rem', fontWeight: 700 }}>{datasetInfo.class_1_samples}</div>
                    </div>
                  </div>
                  <p style={{ marginTop: 'var(--space-3)', color: 'var(--text-subtle)' }}>
                    Your dataset is ready! Go to the <strong>Training Studio</strong> tab to start training.
                  </p>
                </div>
              )}

              {!datasetInfo && (
                <div style={{ background: 'rgba(0,0,0,0.02)', padding: 'var(--space-4)', borderRadius: '12px' }}>
                  <h4>📋 Requirements Checklist</h4>
                  <ul style={{ marginTop: 'var(--space-2)', lineHeight: '2', color: 'var(--text-subtle)' }}>
                    <li>✓ CSV file format</li>
                    <li>✓ Exactly 129 columns (128 features + 1 label)</li>
                    <li>✓ Labels must be 0 or 1</li>
                    <li>✓ Values normalized between 0 and 1</li>
                    <li>✓ At least 10 samples (200+ recommended)</li>
                    <li>✓ No missing values</li>
                  </ul>
                  <p style={{ marginTop: 'var(--space-3)', fontSize: '0.875rem', color: 'var(--text-muted)' }}>
                    Don't have data yet? Check the other tabs to learn how to collect and format it!
                  </p>
                </div>
              )}
            </>
          )}

          {/* Collect Data Section */}
          {activeSection === 'collect' && (
            <>
              <section>
                <h3>🎯 How to Collect Data</h3>
                <p style={{ color: 'var(--text-subtle)' }}>
                  Learn how to gather sensor data for different applications
                </p>
              </section>

              <div style={{ background: 'rgba(152,232,186,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-green)' }}>
                <h4>Example 1: Motion Detection 🏃</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
                  Using an accelerometer to detect movement:
                </p>
                <ol style={{ marginTop: 'var(--space-2)', lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li><strong>Collect "No Motion" samples (Label 0):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Place sensor on stable surface</li>
                      <li>Record 128 readings over ~1 second</li>
                      <li>Repeat 100+ times in different positions</li>
                    </ul>
                  </li>
                  <li style={{ marginTop: 'var(--space-2)' }}><strong>Collect "Motion" samples (Label 1):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Move sensor (shake, tilt, rotate)</li>
                      <li>Record 128 readings during movement</li>
                      <li>Vary speed and direction</li>
                    </ul>
                  </li>
                </ol>
              </div>

              <div style={{ background: 'rgba(251,239,120,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-yellow)' }}>
                <h4>Example 2: Sound Recognition 🎤</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
                  Recognizing voice commands or specific sounds:
                </p>
                <ol style={{ marginTop: 'var(--space-2)', lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li><strong>Record "Start" command (Label 0):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Say "start" into microphone</li>
                      <li>Sample at 8kHz for ~16ms (128 samples)</li>
                      <li>Repeat with different voices/volumes</li>
                    </ul>
                  </li>
                  <li style={{ marginTop: 'var(--space-2)' }}><strong>Record "Stop" command (Label 1):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Say "stop" into microphone</li>
                      <li>Same sampling rate and duration</li>
                      <li>Vary pronunciation and tone</li>
                    </ul>
                  </li>
                </ol>
              </div>

              <div style={{ background: 'rgba(232,209,250,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-purple)' }}>
                <h4>Example 3: Vibration Monitoring 🏭</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
                  Detecting machine failures in factories:
                </p>
                <ol style={{ marginTop: 'var(--space-2)', lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li><strong>Normal operation (Label 0):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Attach sensor to working machine</li>
                      <li>Record vibration patterns</li>
                      <li>Collect during different speeds/loads</li>
                    </ul>
                  </li>
                  <li style={{ marginTop: 'var(--space-2)' }}><strong>Faulty operation (Label 1):</strong>
                    <ul style={{ marginTop: 'var(--space-1)' }}>
                      <li>Record abnormal vibrations</li>
                      <li>Include bearing failures, imbalances</li>
                      <li>Vary fault severity</li>
                    </ul>
                  </li>
                </ol>
              </div>

              <section>
                <h3>💡 Collection Tips</h3>
                <ul style={{ lineHeight: '2', color: 'var(--text-subtle)' }}>
                  <li><strong>Quantity:</strong> Aim for 200+ samples per class</li>
                  <li><strong>Balance:</strong> Equal samples for each label</li>
                  <li><strong>Variety:</strong> Different conditions, speeds, volumes</li>
                  <li><strong>Consistency:</strong> Same sampling rate for all data</li>
                </ul>
              </section>
            </>
          )}

          {/* Format Guide Section */}
          {activeSection === 'format' && (
            <>
              <section>
                <h3>📝 Format Your Data</h3>
                <p style={{ color: 'var(--text-subtle)' }}>
                  Convert your sensor readings into the correct CSV format
                </p>
              </section>

              <div style={{ background: 'rgba(0,0,0,0.02)', padding: 'var(--space-4)', borderRadius: '12px' }}>
                <h4>CSV Structure</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)', marginBottom: 'var(--space-2)' }}>
                  Each row = one sample with 128 sensor values + 1 label:
                </p>
                <pre style={{
                  background: 'rgba(0,0,0,0.05)',
                  padding: 'var(--space-3)',
                  borderRadius: '8px',
                  fontSize: '0.875rem',
                  overflow: 'auto'
                }}>
                  {`0.5,0.3,0.7,0.2,...(128 values total),0
0.1,0.9,0.4,0.6,...(128 values total),1
0.3,0.2,0.8,0.5,...(128 values total),0`}
                </pre>
              </div>

              <section>
                <h4>Using Python (Recommended)</h4>
                <p style={{ color: 'var(--text-subtle)', marginBottom: 'var(--space-2)' }}>
                  Quick script to convert your sensor data:
                </p>
                <pre style={{
                  background: 'rgba(0,0,0,0.05)',
                  padding: 'var(--space-3)',
                  borderRadius: '12px',
                  fontSize: '0.8rem',
                  overflow: 'auto',
                  maxHeight: '400px',
                  lineHeight: '1.6'
                }}>
                  {`import numpy as np
import pandas as pd

# Your sensor readings (replace with actual data)
class_0_samples = []  # List of 128-value arrays
class_1_samples = []  # List of 128-value arrays

all_data = []
all_labels = []

# Process Class 0
for sample in class_0_samples:
    # Normalize to 0-1
    normalized = (sample - sample.min()) / (sample.max() - sample.min())
    all_data.append(normalized)
    all_labels.append(0)

# Process Class 1
for sample in class_1_samples:
    normalized = (sample - sample.min()) / (sample.max() - sample.min())
    all_data.append(normalized)
    all_labels.append(1)

# Create CSV
df = pd.DataFrame(all_data)
df['label'] = all_labels
df.to_csv('my_dataset.csv', index=False, header=False)
print(f"✅ Created {len(all_data)} samples")`}
                </pre>
              </section>

              <section>
                <h4>Using Excel/Sheets</h4>
                <ol style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>Create spreadsheet with 129 columns</li>
                  <li>Columns 1-128: Your sensor values (0-1 range)</li>
                  <li>Column 129: Label (0 or 1)</li>
                  <li>Each row = one sample</li>
                  <li>Save as CSV (no headers)</li>
                </ol>
              </section>

              <div style={{ background: 'var(--brand-yellow)', padding: 'var(--space-4)', borderRadius: '12px' }}>
                <h4>⚠️ Common Mistakes</h4>
                <ul style={{ marginTop: 'var(--space-2)', lineHeight: '1.8' }}>
                  <li><strong>Wrong number of columns:</strong> Must be exactly 129</li>
                  <li><strong>Values not normalized:</strong> All must be 0-1</li>
                  <li><strong>String labels:</strong> Use numbers 0 and 1, not "yes"/"no"</li>
                  <li><strong>Missing values:</strong> No empty cells allowed</li>
                  <li><strong>Headers included:</strong> CSV should have no header row</li>
                </ul>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

// Deployment Guide Component
function DeploymentGuide() {
  const [activeStep, setActiveStep] = useState('test'); // 'test', 'esp32', 'examples'

  return (
    <div style={{ maxWidth: '1000px', margin: '0 auto' }}>
      <div className="card">
        <div className="card-header">
          <h2><Code size={24} style={{ verticalAlign: 'middle', marginRight: '8px' }} aria-hidden="true" />Deploy Your AI to Hardware</h2>
          <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
            Step-by-step guide for beginners - no programming experience required!
          </p>
        </div>

        {/* Step Navigation */}
        <div style={{ borderBottom: '1px solid var(--border)', padding: '0 var(--space-4)' }}>
          <div style={{ display: 'flex', gap: 'var(--space-3)', overflowX: 'auto' }}>
            <button
              onClick={() => setActiveStep('test')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeStep === 'test' ? 'var(--black)' : 'transparent'}`,
                color: activeStep === 'test' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              1. Test on Computer
            </button>
            <button
              onClick={() => setActiveStep('esp32')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeStep === 'esp32' ? 'var(--black)' : 'transparent'}`,
                color: activeStep === 'esp32' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              2. Deploy to ESP32
            </button>
            <button
              onClick={() => setActiveStep('examples')}
              style={{
                padding: 'var(--space-3) var(--space-2)',
                background: 'none',
                border: 'none',
                borderBottom: `3px solid ${activeStep === 'examples' ? 'var(--black)' : 'transparent'}`,
                color: activeStep === 'examples' ? 'var(--black)' : 'var(--text-muted)',
                fontWeight: 500,
                cursor: 'pointer',
                height: 'auto'
              }}
            >
              3. Real Examples
            </button>
          </div>
        </div>

        <div className="card-content" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>

          {/* Test on Computer */}
          {activeStep === 'test' && (
            <>
              <section>
                <h3>📦 What You'll Need</h3>
                <ul style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>Your exported <code>ngn_model.h</code> file</li>
                  <li>A C++ compiler (we'll install this together)</li>
                  <li>5 minutes of your time</li>
                </ul>
              </section>

              <section>
                <h3>Step 1: Install C++ Compiler</h3>
                <div style={{ background: 'rgba(152,232,186,0.1)', padding: 'var(--space-3)', borderRadius: '12px', border: '1px solid var(--brand-green)', marginTop: 'var(--space-2)' }}>
                  <strong>On Mac:</strong>
                  <ol style={{ marginTop: 'var(--space-2)', lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                    <li>Open Terminal (press Cmd + Space, type "Terminal")</li>
                    <li>Type: <code>xcode-select --install</code></li>
                    <li>Click "Install" and wait 5-10 minutes</li>
                  </ol>
                </div>
                <div style={{ background: 'rgba(251,239,120,0.1)', padding: 'var(--space-3)', borderRadius: '12px', border: '1px solid var(--brand-yellow)', marginTop: 'var(--space-2)' }}>
                  <strong>On Windows:</strong>
                  <ol style={{ marginTop: 'var(--space-2)', lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                    <li>Download MinGW from: <a href="https://sourceforge.net/projects/mingw/" target="_blank" rel="noopener noreferrer">sourceforge.net/projects/mingw</a></li>
                    <li>Run installer and select "mingw32-gcc-g++"</li>
                    <li>Click "Apply Changes"</li>
                  </ol>
                </div>
              </section>

              <section>
                <h3>Step 2: Create Test Program</h3>
                <p style={{ color: 'var(--text-subtle)', marginBottom: 'var(--space-2)' }}>
                  Create a new file called <code>test.cpp</code> and paste this code:
                </p>
                <pre style={{
                  background: 'rgba(0,0,0,0.05)',
                  padding: 'var(--space-3)',
                  borderRadius: '12px',
                  overflow: 'auto',
                  fontSize: '0.875rem',
                  lineHeight: '1.6'
                }}>
                  {`#include <iostream>
#include "ngn_model.h"

int main() {
    std::cout << "Testing your AI...\\n\\n";
    
    // Prepare test data
    float sensor_data[INPUT_LENGTH];
    for(int i = 0; i < INPUT_LENGTH; i++) {
        sensor_data[i] = 0.5f;
    }
    
    // Run AI
    float predictions[NUM_CLASSES];
    ngn_inference(sensor_data, predictions);
    
    // Show results
    std::cout << "Class 0: " << predictions[0] << "\\n";
    std::cout << "Class 1: " << predictions[1] << "\\n";
    std::cout << "\\nSuccess! Your AI works!\\n";
    return 0;
}`}
                </pre>
              </section>

              <section>
                <h3>Step 3: Compile and Run</h3>
                <p style={{ color: 'var(--text-subtle)', marginBottom: 'var(--space-2)' }}>
                  In Terminal/Command Prompt, navigate to your folder and run:
                </p>
                <code style={{ display: 'block', background: 'rgba(0,0,0,0.05)', padding: 'var(--space-2)', borderRadius: '8px' }}>
                  g++ test.cpp -o test -std=c++11
                </code>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)' }}>
                  Then run: <code>./test</code> (Mac/Linux) or <code>test.exe</code> (Windows)
                </p>
                <div style={{ background: 'var(--brand-green)', padding: 'var(--space-3)', borderRadius: '12px', marginTop: 'var(--space-3)' }}>
                  <strong>✅ Expected Output:</strong>
                  <pre style={{ marginTop: 'var(--space-2)', background: 'rgba(0,0,0,0.1)', padding: 'var(--space-2)', borderRadius: '8px' }}>
                    {`Testing your AI...

Class 0: 0.523
Class 1: 0.477

Success! Your AI works!`}
                  </pre>
                </div>
              </section>
            </>
          )}

          {/* ESP32 Deployment */}
          {activeStep === 'esp32' && (
            <>
              <section>
                <h3>🔌 What You'll Need</h3>
                <ul style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>ESP32 board ($5-10 on Amazon)</li>
                  <li>USB cable (usually comes with board)</li>
                  <li>Arduino IDE (free software)</li>
                </ul>
              </section>

              <section>
                <h3>Step 1: Install Arduino IDE</h3>
                <ol style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>Go to: <a href="https://www.arduino.cc/en/software" target="_blank" rel="noopener noreferrer">arduino.cc/en/software</a></li>
                  <li>Download for your operating system</li>
                  <li>Install (just click "Next" through installer)</li>
                  <li>Open Arduino IDE</li>
                </ol>
              </section>

              <section>
                <h3>Step 2: Add ESP32 Support</h3>
                <ol style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>In Arduino IDE: <strong>File → Preferences</strong></li>
                  <li>Find "Additional Board Manager URLs"</li>
                  <li>Paste: <code style={{ fontSize: '0.75rem' }}>https://dl.espressif.com/dl/package_esp32_index.json</code></li>
                  <li>Click OK</li>
                  <li>Go to: <strong>Tools → Board → Boards Manager</strong></li>
                  <li>Search "esp32" and click Install</li>
                </ol>
              </section>

              <section>
                <h3>Step 3: Create Your Project</h3>
                <p style={{ color: 'var(--text-subtle)', marginBottom: 'var(--space-2)' }}>
                  Click <strong>File → New</strong>, delete everything, and paste:
                </p>
                <pre style={{
                  background: 'rgba(0,0,0,0.05)',
                  padding: 'var(--space-3)',
                  borderRadius: '12px',
                  overflow: 'auto',
                  fontSize: '0.875rem',
                  lineHeight: '1.6',
                  maxHeight: '400px'
                }}>
                  {`#include "ngn_model.h"

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("NeuroForgr AI Running!");
}

void loop() {
  // Collect data (using random for demo)
  float sensor_data[INPUT_LENGTH];
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = random(0, 100) / 100.0;
  }
  
  // Run AI
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // Show result
  Serial.print("Prediction: ");
  if(predictions[0] > predictions[1]) {
    Serial.print("Class 0 (");
    Serial.print(predictions[0] * 100);
    Serial.println("%)");
  } else {
    Serial.print("Class 1 (");
    Serial.print(predictions[1] * 100);
    Serial.println("%)");
  }
  
  delay(2000);
}`}
                </pre>
              </section>

              <section>
                <h3>Step 4: Add Your Model</h3>
                <ol style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>Save your project: <strong>File → Save As</strong> → Name it "MyAI"</li>
                  <li>Click <strong>Sketch → Show Sketch Folder</strong></li>
                  <li>Copy your <code>ngn_model.h</code> file into this folder</li>
                </ol>
              </section>

              <section>
                <h3>Step 5: Upload!</h3>
                <ol style={{ lineHeight: '1.8', color: 'var(--text-subtle)' }}>
                  <li>Connect ESP32 to computer with USB</li>
                  <li><strong>Tools → Board</strong> → Select "ESP32 Dev Module"</li>
                  <li><strong>Tools → Port</strong> → Select your ESP32 port</li>
                  <li>Click Upload button (→ arrow icon)</li>
                  <li>Wait for "Done uploading"</li>
                  <li>Click Serial Monitor (magnifying glass icon)</li>
                  <li>Set speed to "115200"</li>
                </ol>
                <div style={{ background: 'var(--brand-green)', padding: 'var(--space-3)', borderRadius: '12px', marginTop: 'var(--space-3)' }}>
                  <strong>🎉 You should see predictions scrolling!</strong>
                  <pre style={{ marginTop: 'var(--space-2)', background: 'rgba(0,0,0,0.1)', padding: 'var(--space-2)', borderRadius: '8px' }}>
                    {`NeuroForgr AI Running!
Prediction: Class 0 (67.3%)
Prediction: Class 1 (52.1%)
Prediction: Class 0 (78.9%)`}
                  </pre>
                </div>
              </section>
            </>
          )}

          {/* Real Examples */}
          {activeStep === 'examples' && (
            <>
              <section>
                <h3>🚀 Real-World Applications</h3>
                <p style={{ color: 'var(--text-subtle)' }}>
                  Now that your AI is running, here's how to use it for actual tasks:
                </p>
              </section>

              <section style={{ background: 'rgba(152,232,186,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-green)' }}>
                <h4>Example 1: Motion Detection</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)', marginBottom: 'var(--space-2)' }}>
                  Detect movement using an accelerometer sensor:
                </p>
                <pre style={{ background: 'rgba(0,0,0,0.05)', padding: 'var(--space-2)', borderRadius: '8px', fontSize: '0.8rem', overflow: 'auto' }}>
                  {`void loop() {
  float sensor_data[INPUT_LENGTH];
  
  // Read from accelerometer
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = analogRead(A0) / 1023.0;
    delayMicroseconds(100);
  }
  
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // If motion detected
  if(predictions[1] > 0.8) {
    digitalWrite(LED_PIN, HIGH);
    Serial.println("Motion detected!");
  }
}`}
                </pre>
              </section>

              <section style={{ background: 'rgba(251,239,120,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-yellow)' }}>
                <h4>Example 2: Sound Recognition</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)', marginBottom: 'var(--space-2)' }}>
                  Recognize voice commands or specific sounds:
                </p>
                <pre style={{ background: 'rgba(0,0,0,0.05)', padding: 'var(--space-2)', borderRadius: '8px', fontSize: '0.8rem', overflow: 'auto' }}>
                  {`void loop() {
  float sensor_data[INPUT_LENGTH];
  
  // Record audio samples
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = analogRead(MIC_PIN) / 1023.0;
    delayMicroseconds(125); // 8kHz sampling
  }
  
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // If wake word detected
  if(predictions[1] > 0.9) {
    Serial.println("Wake word detected!");
    // Turn on device, etc.
  }
}`}
                </pre>
              </section>

              <section style={{ background: 'rgba(232,209,250,0.1)', padding: 'var(--space-4)', borderRadius: '20px', border: '1px solid var(--brand-purple)' }}>
                <h4>Example 3: Vibration Monitoring</h4>
                <p style={{ color: 'var(--text-subtle)', marginTop: 'var(--space-2)', marginBottom: 'var(--space-2)' }}>
                  Detect machine failures in factories:
                </p>
                <pre style={{ background: 'rgba(0,0,0,0.05)', padding: 'var(--space-2)', borderRadius: '8px', fontSize: '0.8rem', overflow: 'auto' }}>
                  {`void loop() {
  float sensor_data[INPUT_LENGTH];
  
  // Read vibration sensor
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = analogRead(VIBRATION_PIN) / 1023.0;
    delay(10);
  }
  
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // If abnormal vibration (failure)
  if(predictions[1] > 0.85) {
    Serial.println("WARNING: Machine failure!");
    sendAlert(); // Send notification
  }
}`}
                </pre>
              </section>

              <section>
                <h3>💡 Tips for Success</h3>
                <ul style={{ lineHeight: '2', color: 'var(--text-subtle)' }}>
                  <li><strong>Normalize your data:</strong> Sensor values should be between 0 and 1</li>
                  <li><strong>Match training data:</strong> Real sensors should match what you trained on</li>
                  <li><strong>Adjust threshold:</strong> Change 0.8 or 0.9 to tune sensitivity</li>
                  <li><strong>Add debouncing:</strong> Require multiple positive predictions to avoid false alarms</li>
                </ul>
              </section>
            </>
          )}

          {/* Bottom CTA */}
          <div style={{
            background: 'var(--brand-yellow)',
            padding: 'var(--space-5)',
            borderRadius: '20px',
            textAlign: 'center',
            marginTop: 'var(--space-3)'
          }}>
            <h3 style={{ marginBottom: 'var(--space-2)' }}>Need the Complete Guide?</h3>
            <p style={{ color: 'var(--text-subtle)', marginBottom: 'var(--space-3)' }}>
              Download the full deployment guide with detailed instructions, troubleshooting, and more examples
            </p>
            <a
              href="/DEPLOYMENT_GUIDE.md"
              download
              style={{ textDecoration: 'none' }}
            >
              <button className="btn-secondary" style={{ background: 'var(--white)' }}>
                <Book size={18} aria-hidden="true" /> Download Full Guide
              </button>
            </a>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App
