/* ========================================
   AI For AI - JavaScript Application
   ======================================== */

// API Configuration
const API_BASE_URL = 'http://localhost:8000';
const WS_URL = 'ws://localhost:8000/ws/chat';

// Global state
let currentDatasetId = null;
let chatSocket = null;
let chatMessages = [];

// ========================================
// Chat Widget Functions
// ========================================

function toggleChat() {
    const chatWidget = document.getElementById('chatWidget');
    if (chatWidget) {
        chatWidget.classList.toggle('open');
        if (chatWidget.classList.contains('open') && !chatSocket) {
            initChatWebSocket();
        }
    }
}

function initChatWebSocket() {
    try {
        chatSocket = new WebSocket(WS_URL);
        
        chatSocket.onopen = () => {
            console.log('Chat WebSocket connected');
        };
        
        chatSocket.onmessage = (event) => {
            const data = JSON.parse(event.data);
            addChatMessage(data.content, 'bot');
        };
        
        chatSocket.onclose = () => {
            console.log('Chat WebSocket closed');
            chatSocket = null;
        };
        
        chatSocket.onerror = (error) => {
            console.error('Chat WebSocket error:', error);
            addChatMessage('Connection error. Please try again later.', 'bot');
        };
    } catch (error) {
        console.error('Failed to connect to chat:', error);
    }
}

function sendChatMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();
    
    if (!message) return;
    
    // Add user message to UI
    addChatMessage(message, 'user');
    
    // Send to backend
    if (chatSocket && chatSocket.readyState === WebSocket.OPEN) {
        chatSocket.send(JSON.stringify({ content: message }));
    } else {
        // Fallback: display offline message
        addChatMessage('I\'m currently offline. Please make sure the server is running.', 'bot');
    }
    
    // Clear input
    input.value = '';
}

function handleChatKeypress(event) {
    if (event.key === 'Enter') {
        sendChatMessage();
    }
}

function addChatMessage(content, type) {
    const messagesContainer = document.getElementById('chatMessages');
    if (!messagesContainer) return;
    
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${type}`;
    
    // Parse markdown-like formatting
    content = content
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');
    
    messageDiv.innerHTML = content;
    messagesContainer.appendChild(messageDiv);
    
    // Scroll to bottom
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// ========================================
// File Upload Functions
// ========================================

// Drag and drop handlers
document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('uploadZone');
    
    if (uploadZone) {
        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        });
        
        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('dragover');
        });
        
        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                uploadFile(files[0]);
            }
        });
    }
    
    // Load datasets if on datasets page
    if (document.getElementById('datasetsContainer')) {
        loadDatasets();
    }
});

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        uploadFile(file);
    }
}

async function uploadFile(file) {
    // Validate file type
    const allowedExtensions = ['csv', 'json', 'parquet'];
    const extension = file.name.split('.').pop().toLowerCase();
    
    if (!allowedExtensions.includes(extension)) {
        showAlert(`Invalid file type. Allowed: ${allowedExtensions.join(', ')}`, 'danger');
        return;
    }
    
    // Show progress
    const progressContainer = document.getElementById('uploadProgress');
    const progressBar = document.getElementById('progressBar');
    const fileName = document.getElementById('uploadFileName');
    const percentText = document.getElementById('uploadPercent');
    
    if (progressContainer) {
        progressContainer.classList.add('show');
        fileName.textContent = file.name;
    }
    
    // Create form data
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        // Upload with progress tracking
        const xhr = new XMLHttpRequest();
        
        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const percent = Math.round((e.loaded / e.total) * 100);
                if (progressBar) progressBar.style.width = percent + '%';
                if (percentText) percentText.textContent = percent + '%';
            }
        });
        
        xhr.onload = function() {
            if (xhr.status === 200) {
                const response = JSON.parse(xhr.responseText);
                currentDatasetId = response.dataset_id;
                showDataPreview(response);
                showAlert('Dataset uploaded successfully!', 'success');
            } else {
                const error = JSON.parse(xhr.responseText);
                showAlert(error.detail || 'Upload failed', 'danger');
            }
        };
        
        xhr.onerror = function() {
            showAlert('Upload failed. Please check if the server is running.', 'danger');
        };
        
        xhr.open('POST', `${API_BASE_URL}/api/upload/`);
        xhr.send(formData);
        
    } catch (error) {
        console.error('Upload error:', error);
        showAlert('Upload failed: ' + error.message, 'danger');
    }
}

function showDataPreview(data) {
    const previewContainer = document.getElementById('dataPreview');
    if (!previewContainer) return;
    
    previewContainer.classList.add('show');
    
    // Update row count
    document.getElementById('previewRowCount').textContent = `${data.row_count} rows × ${data.column_count} cols`;
    
    // Build table header
    const thead = document.getElementById('previewTableHead');
    const tbody = document.getElementById('previewTableBody');
    
    if (data.preview && data.preview.length > 0) {
        const columns = Object.keys(data.preview[0]);
        
        thead.innerHTML = '<tr>' + columns.map(col => `<th>${col}</th>`).join('') + '</tr>';
        
        tbody.innerHTML = data.preview.map(row => 
            '<tr>' + columns.map(col => `<td>${row[col] ?? ''}</td>`).join('') + '</tr>'
        ).join('');
    }
    
    // Show stats
    const statsGrid = document.getElementById('statsGrid');
    if (statsGrid) {
        statsGrid.innerHTML = `
            <div class="stat-item">
                <div class="stat-value">${data.row_count.toLocaleString()}</div>
                <div class="stat-label">Rows</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${data.column_count}</div>
                <div class="stat-label">Columns</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${data.structure_type}</div>
                <div class="stat-label">Structure</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${data.suggested_target || 'None'}</div>
                <div class="stat-label">Suggested Target</div>
            </div>
        `;
    }
    
    // Load full analysis for column types
    loadDatasetAnalysis(data.dataset_id);
    
    // Show issues if any
    if (data.issues && data.issues.length > 0) {
        showIssues(data.issues);
    }
    
    // Show train button
    const trainBtn = document.getElementById('trainBtn');
    if (trainBtn) {
        trainBtn.style.display = 'inline-flex';
        trainBtn.href = `training.html?dataset=${data.dataset_id}`;
    }
}

async function loadDatasetAnalysis(datasetId) {
    try {
        const response = await fetch(`${API_BASE_URL}/api/datasets/${datasetId}/analysis`);
        if (response.ok) {
            const data = await response.json();
            showColumnTypes(data.column_metadata);
        }
    } catch (error) {
        console.error('Failed to load analysis:', error);
    }
}

function showColumnTypes(columnMetadata) {
    const container = document.getElementById('columnTypesContainer');
    if (!container) return;
    
    container.innerHTML = Object.entries(columnMetadata).map(([colName, meta]) => `
        <div class="column-badge">
            <span class="name">${colName}</span>
            <span class="type type-${meta.type}">${meta.type}</span>
            ${meta.missing_pct > 0 ? `<span class="text-muted">(${meta.missing_pct}% missing)</span>` : ''}
        </div>
    `).join('');
}

function showIssues(issues) {
    const issuesList = document.getElementById('issuesList');
    const issuesContainer = document.getElementById('issuesContainer');
    
    if (!issuesList || !issuesContainer) return;
    
    issuesList.style.display = 'block';
    
    issuesContainer.innerHTML = issues.map(issue => `
        <div class="issue-item severity-${issue.severity}">
            <div class="issue-icon">
                ${issue.severity === 'high' ? '<i class="bi bi-exclamation-triangle text-danger"></i>' : 
                  issue.severity === 'medium' ? '<i class="bi bi-exclamation-circle text-warning"></i>' :
                  '<i class="bi bi-info-circle text-info"></i>'}
            </div>
            <div class="issue-content">
                <h6>${issue.type.replace(/_/g, ' ').toUpperCase()}</h6>
                <p>${issue.message}</p>
            </div>
        </div>
    `).join('');
}

// ========================================
// Datasets Page Functions
// ========================================

async function loadDatasets() {
    const container = document.getElementById('datasetsContainer');
    if (!container) return;
    
    container.innerHTML = '<div class="text-center py-5"><div class="loading-spinner"></div></div>';
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/datasets/`);
        if (response.ok) {
            const data = await response.json();
            displayDatasets(data.datasets);
        } else {
            container.innerHTML = '<div class="empty-state"><i class="bi bi-database-x"></i><p>Failed to load datasets</p></div>';
        }
    } catch (error) {
        console.error('Failed to load datasets:', error);
        container.innerHTML = '<div class="empty-state"><i class="bi bi-wifi-off"></i><p>Cannot connect to server</p></div>';
    }
}

function displayDatasets(datasets) {
    const container = document.getElementById('datasetsContainer');
    if (!container) return;
    
    if (datasets.length === 0) {
        container.innerHTML = `
            <div class="empty-state">
                <i class="bi bi-database"></i>
                <h5>No datasets yet</h5>
                <p>Upload your first dataset to get started</p>
                <a href="upload.html" class="btn btn-primary mt-3">
                    <i class="bi bi-cloud-upload me-2"></i>Upload Dataset
                </a>
            </div>
        `;
        return;
    }
    
    container.innerHTML = `
        <div class="datasets-grid">
            ${datasets.map(ds => `
                <div class="dataset-card">
                    <h5><i class="bi bi-file-earmark-spreadsheet"></i>${ds.filename}</h5>
                    <div class="dataset-meta">
                        <span><i class="bi bi-grid me-1"></i>${ds.row_count?.toLocaleString() || '?'} rows</span>
                        <span><i class="bi bi-columns me-1"></i>${ds.column_count || '?'} cols</span>
                        <span><i class="bi bi-clock me-1"></i>${new Date(ds.upload_time).toLocaleDateString()}</span>
                    </div>
                    <div class="d-flex gap-2 flex-wrap mb-3">
                        ${ds.structure_type ? `<span class="badge bg-info">${ds.structure_type}</span>` : ''}
                        ${ds.problem_type ? `<span class="badge bg-primary">${ds.problem_type}</span>` : ''}
                        ${ds.target_column ? `<span class="badge bg-success">Target: ${ds.target_column}</span>` : ''}
                    </div>
                    <div class="dataset-actions">
                        <a href="training.html?dataset=${ds.id}" class="btn btn-sm btn-primary">
                            <i class="bi bi-play me-1"></i>Train
                        </a>
                        <button class="btn btn-sm btn-outline-secondary" onclick="viewDataset(${ds.id})">
                            <i class="bi bi-eye me-1"></i>View
                        </button>
                        <button class="btn btn-sm btn-outline-danger" onclick="deleteDataset(${ds.id})">
                            <i class="bi bi-trash"></i>
                        </button>
                    </div>
                </div>
            `).join('')}
        </div>
    `;
}

async function deleteDataset(id) {
    if (!confirm('Are you sure you want to delete this dataset?')) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/api/datasets/${id}`, {
            method: 'DELETE'
        });
        
        if (response.ok) {
            showAlert('Dataset deleted successfully', 'success');
            loadDatasets();
        } else {
            showAlert('Failed to delete dataset', 'danger');
        }
    } catch (error) {
        console.error('Delete error:', error);
        showAlert('Failed to delete dataset', 'danger');
    }
}

function viewDataset(id) {
    window.location.href = `upload.html?view=${id}`;
}

// ========================================
// Utility Functions
// ========================================

function showAlert(message, type = 'info') {
    // Remove existing alerts
    const existingAlerts = document.querySelectorAll('.floating-alert');
    existingAlerts.forEach(alert => alert.remove());
    
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} floating-alert position-fixed`;
    alertDiv.style.cssText = 'top: 80px; right: 20px; z-index: 1050; max-width: 400px; animation: slideUp 0.3s ease;';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" onclick="this.parentElement.remove()"></button>
    `;
    
    document.body.appendChild(alertDiv);
    
    // Auto-remove after 5 seconds
    setTimeout(() => alertDiv.remove(), 5000);
}

// Check for dataset view mode on page load
document.addEventListener('DOMContentLoaded', () => {
    const urlParams = new URLSearchParams(window.location.search);
    const viewId = urlParams.get('view');
    
    if (viewId && document.getElementById('dataPreview')) {
        loadDatasetForView(viewId);
    }
});

async function loadDatasetForView(id) {
    try {
        const response = await fetch(`${API_BASE_URL}/api/datasets/${id}/analysis`);
        if (response.ok) {
            const data = await response.json();
            currentDatasetId = id;
            
            // Transform data to match upload response format
            const uploadFormat = {
                dataset_id: id,
                filename: data.filename,
                row_count: data.row_count,
                column_count: data.column_count,
                structure_type: data.structure_type,
                suggested_target: data.suggested_target,
                preview: data.preview,
                issues: data.issues
            };
            
            showDataPreview(uploadFormat);
            showColumnTypes(data.column_metadata);
        }
    } catch (error) {
        console.error('Failed to load dataset:', error);
        showAlert('Failed to load dataset', 'danger');
    }
}
