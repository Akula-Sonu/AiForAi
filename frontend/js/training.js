/* ========================================
   Training Page JavaScript
   ======================================== */

// State
let selectedDataset = null;
let selectedTarget = null;
let selectedModel = null;
let problemType = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    loadDatasets();
    loadAllModels();
    
    // Check URL params for dataset
    const urlParams = new URLSearchParams(window.location.search);
    const datasetId = urlParams.get('dataset');
    if (datasetId) {
        setTimeout(() => {
            document.getElementById('datasetSelect').value = datasetId;
            onDatasetSelect();
        }, 500);
    }
});

// Load available datasets
async function loadDatasets() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/datasets/`);
        if (response.ok) {
            const data = await response.json();
            const select = document.getElementById('datasetSelect');
            
            data.datasets.forEach(ds => {
                const option = document.createElement('option');
                option.value = ds.id;
                option.textContent = `${ds.filename} (${ds.row_count} rows)`;
                select.appendChild(option);
            });
        }
    } catch (error) {
        console.error('Failed to load datasets:', error);
    }
}

// Load all available models
async function loadAllModels() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/models`);
        if (response.ok) {
            const data = await response.json();
            const select = document.getElementById('modelSelect');
            
            Object.entries(data.models).forEach(([name, info]) => {
                const option = document.createElement('option');
                option.value = name;
                option.textContent = `${info.display_name} (${info.category})`;
                select.appendChild(option);
            });
            
            select.addEventListener('change', () => {
                selectedModel = select.value;
                updateTrainButton();
            });
        }
    } catch (error) {
        console.error('Failed to load models:', error);
    }
}

// On dataset selection
async function onDatasetSelect() {
    const datasetId = document.getElementById('datasetSelect').value;
    if (!datasetId) return;
    
    selectedDataset = datasetId;
    
    try {
        // Load dataset details
        const response = await fetch(`${API_BASE_URL}/api/datasets/${datasetId}/analysis`);
        if (response.ok) {
            const data = await response.json();
            
            // Update info display
            document.getElementById('datasetInfo').style.display = 'block';
            document.getElementById('infoRows').textContent = data.row_count.toLocaleString();
            document.getElementById('infoCols').textContent = data.column_count;
            
            // Populate target column dropdown
            const targetSelect = document.getElementById('targetSelect');
            targetSelect.innerHTML = '<option value="">Select target column...</option>';
            
            Object.keys(data.column_metadata).forEach(col => {
                const option = document.createElement('option');
                option.value = col;
                option.textContent = `${col} (${data.column_metadata[col].type})`;
                targetSelect.appendChild(option);
            });
            
            // Pre-select suggested target
            if (data.suggested_target) {
                targetSelect.value = data.suggested_target;
                selectedTarget = data.suggested_target;
                document.getElementById('infoTarget').textContent = data.suggested_target;
                detectProblemType();
            }
        }
    } catch (error) {
        console.error('Failed to load dataset:', error);
    }
}

// On target column selection
function onTargetSelect() {
    selectedTarget = document.getElementById('targetSelect').value;
    document.getElementById('infoTarget').textContent = selectedTarget || '-';
    
    if (selectedTarget) {
        detectProblemType();
    }
}

// Detect problem type
async function detectProblemType() {
    if (!selectedDataset || !selectedTarget) return;
    
    document.getElementById('problemSection').style.display = 'block';
    document.getElementById('problemDetection').innerHTML = `
        <div class="d-flex align-items-center gap-3">
            <div class="loading-spinner"></div>
            <span>Detecting problem type...</span>
        </div>
    `;
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/detect-problem`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_id: parseInt(selectedDataset),
                target_column: selectedTarget
            })
        });
        
        if (response.ok) {
            const data = await response.json();
            problemType = data.problem_type;
            
            document.getElementById('problemDetection').innerHTML = `
                <div class="d-flex align-items-center gap-3">
                    <span class="badge bg-primary fs-6">${data.display_name}</span>
                    <span class="text-muted">${data.reasoning}</span>
                </div>
                <div class="mt-2">
                    <small class="text-muted">Confidence: ${Math.round(data.confidence * 100)}%</small>
                </div>
            `;
            
            // Get model recommendations
            getRecommendations();
        }
    } catch (error) {
        console.error('Failed to detect problem type:', error);
        document.getElementById('problemDetection').innerHTML = `
            <div class="alert alert-danger">Failed to detect problem type. Please check if the server is running.</div>
        `;
    }
}

// Get model recommendations
async function getRecommendations() {
    document.getElementById('modelSection').style.display = 'block';
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/recommend`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_id: parseInt(selectedDataset),
                target_column: selectedTarget
            })
        });
        
        if (response.ok) {
            const data = await response.json();
            displayRecommendations(data.recommendations);
        }
    } catch (error) {
        console.error('Failed to get recommendations:', error);
    }
    
    document.getElementById('trainSection').style.display = 'block';
}

// Display model recommendations
function displayRecommendations(recommendations) {
    const container = document.getElementById('modelRecommendations');
    container.innerHTML = recommendations.slice(0, 3).map((rec, idx) => `
        <div class="col-md-4">
            <div class="feature-card model-card ${idx === 0 ? 'recommended' : ''}" onclick="selectModel('${rec.model_name}', this)" data-model="${rec.model_name}">
                ${idx === 0 ? '<span class="badge bg-success position-absolute top-0 end-0 m-2">Recommended</span>' : ''}
                <h6 class="mb-2">${rec.display_name}</h6>
                <p class="small text-muted mb-2">${rec.description}</p>
                <div class="small">
                    <strong>Score:</strong> ${rec.score}
                    <ul class="mb-0 mt-1 ps-3">
                        ${rec.reasons.slice(0, 2).map(r => `<li>${r}</li>`).join('')}
                    </ul>
                </div>
            </div>
        </div>
    `).join('');
    
    // Add recommended class style
    const style = document.createElement('style');
    style.textContent = `
        .model-card { cursor: pointer; transition: all 0.3s; position: relative; }
        .model-card:hover { border-color: var(--primary-color); }
        .model-card.selected { border: 2px solid var(--primary-color); background: rgba(99, 102, 241, 0.05); }
    `;
    document.head.appendChild(style);
}

// Select a model
function selectModel(modelName, element) {
    selectedModel = modelName;
    
    // Update UI
    document.querySelectorAll('.model-card').forEach(card => card.classList.remove('selected'));
    if (element) element.classList.add('selected');
    document.getElementById('modelSelect').value = modelName;
    
    updateTrainButton();
}

// Update train button state
function updateTrainButton() {
    const btn = document.getElementById('trainBtn');
    if (selectedDataset && selectedTarget && selectedModel) {
        btn.disabled = false;
        btn.classList.remove('btn-secondary');
        btn.classList.add('btn-primary');
    } else {
        btn.disabled = true;
    }
}

// Start training
async function startTraining() {
    if (!selectedDataset || !selectedTarget || !selectedModel) {
        showAlert('Please select dataset, target, and model', 'warning');
        return;
    }
    
    const testSize = parseFloat(document.getElementById('testSizeSelect').value);
    
    // Show progress
    document.getElementById('trainingProgress').style.display = 'block';
    document.getElementById('trainBtn').disabled = true;
    document.getElementById('trainingStatus').textContent = 'Training in progress...';
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/training/train`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_id: parseInt(selectedDataset),
                target_column: selectedTarget,
                model_name: selectedModel,
                test_size: testSize
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
            showAlert('Training completed successfully!', 'success');
        } else {
            showAlert(`Training failed: ${result.error}`, 'danger');
            document.getElementById('trainingProgress').style.display = 'none';
            document.getElementById('trainBtn').disabled = false;
        }
    } catch (error) {
        console.error('Training error:', error);
        showAlert('Training failed. Check if the server is running.', 'danger');
        document.getElementById('trainingProgress').style.display = 'none';
        document.getElementById('trainBtn').disabled = false;
    }
}

// Display training results
function displayResults(result) {
    document.getElementById('trainingProgress').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'block';
    
    const metrics = result.val_metrics || {};
    const trainMetrics = result.train_metrics || {};
    
    let metricsHtml = '';
    
    // Classification metrics
    if (metrics.accuracy !== undefined) {
        metricsHtml = `
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${(metrics.accuracy * 100).toFixed(1)}%</div><div class="stat-label">Accuracy</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${(metrics.precision * 100).toFixed(1)}%</div><div class="stat-label">Precision</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${(metrics.recall * 100).toFixed(1)}%</div><div class="stat-label">Recall</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${(metrics.f1 * 100).toFixed(1)}%</div><div class="stat-label">F1 Score</div></div></div>
        `;
    }
    // Regression metrics
    else if (metrics.r2 !== undefined) {
        metricsHtml = `
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${metrics.r2.toFixed(3)}</div><div class="stat-label">R² Score</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${metrics.rmse.toFixed(3)}</div><div class="stat-label">RMSE</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${metrics.mae.toFixed(3)}</div><div class="stat-label">MAE</div></div></div>
            <div class="col-md-3"><div class="stat-item"><div class="stat-value">${result.training_time_seconds}s</div><div class="stat-label">Time</div></div></div>
        `;
    }
    
    document.getElementById('resultsContent').innerHTML = `
        <div class="col-12 mb-3">
            <div class="alert alert-success">
                <strong>${result.display_name}</strong> trained successfully on <strong>${result.target_column}</strong> 
                in ${result.training_time_seconds} seconds.
            </div>
        </div>
        <div class="col-12"><h6>Validation Metrics:</h6></div>
        ${metricsHtml}
    `;
    
    document.getElementById('diagnosticsBtn').style.display = 'inline-block';
    if (result.experiment_id) {
        document.getElementById('diagnosticsBtn').href = `diagnostics.html?experiment=${result.experiment_id}`;
    }
}

// Reset training form
function resetTraining() {
    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('trainBtn').disabled = false;
    selectedModel = null;
    document.querySelectorAll('.model-card').forEach(card => card.classList.remove('selected'));
    document.getElementById('modelSelect').value = '';
}
