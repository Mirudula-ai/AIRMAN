import os
import re

main_path = r"app/main.py"
with open(main_path, "r", encoding="utf-8") as f:
    main_code = f.read()

import_fitz = "import fitz\nimport re as regex\n"

endpoint_code = """
@app.post("/ask_batch")
async def ask_batch(file: UploadFile = File(...)):
    if not retriever.is_ready:
        raise HTTPException(
            status_code=400,
            detail="No documents processed yet. Please upload and process documents first."
        )

    try:
        content = await file.read()
        doc = fitz.open(stream=content, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        
        matches = list(regex.finditer(r'(?m)^(\\d+)\\.\\s+(.*?)(?=^\\d+\\.\\s+|\\Z)', text, regex.DOTALL))
        questions = []
        for m in matches:
            q_text = m.group(0).strip()
            q_text = regex.sub(r'\\s+', ' ', q_text)
            questions.append(q_text)
            
        # fallback if regex fails
        if not questions:
            lines = text.split('\\n')
            for line in lines:
                if line.strip().endswith('?'):
                    questions.append(line.strip())
                    
        if not questions:
            raise HTTPException(status_code=400, detail="No questions found in the PDF.")
            
        results = []
        found_count = 0
        not_found_count = 0
        
        for q in questions:
            top_chunks = retriever.retrieve(q, top_k=3)
            answer, citations, confidence = generator.generate_answer(q, top_chunks)
            
            fallback_phrases = ["not available", "does not contain", "sorry", "cannot answer"]
            is_found = True
            ans_lower = answer.lower()
            if any(p in ans_lower for p in fallback_phrases) or confidence < 0.1:
                is_found = False
                
            if is_found:
                found_count += 1
            else:
                not_found_count += 1
                
            formatted_citations = [{"document": c["document"], "page": c["page"]} for c in citations]
                
            results.append({
                "question": q,
                "answer": answer,
                "confidence": round(confidence * 100, 1),
                "is_found": is_found,
                "citations": formatted_citations
            })
            
        return {
            "status": "success",
            "total_questions": len(questions),
            "found": found_count,
            "not_found": not_found_count,
            "results": results
        }
    except Exception as e:
        logger.error(f"Ask batch error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
"""

if "import fitz" not in main_code:
    main_code = main_code.replace("import os", "import os\n" + import_fitz)
    
if "/ask_batch" not in main_code:
    main_code = main_code + "\n" + endpoint_code

with open(main_path, "w", encoding="utf-8") as f:
    f.write(main_code)
    
print("Updated main.py")

html_path = r"app/static/index.html"
with open(html_path, "r", encoding="utf-8") as f:
    html = f.read()

# 1. replace file-input with webkitdirectory
html = html.replace('<input type="file" id="file-input" accept=".pdf" multiple>', '<input type="file" id="file-input" webkitdirectory directory multiple>')

# 2. Add question PDF upload and Graph steps
html = html.replace('<!-- ═══════════ STEP 2: PROCESS ═══════════ -->', 
'''            <!-- ═══════════ STEP 2: UPLOAD QUESTIONS PDF ═══════════ -->
            <div id="step-process" class="step-card" style="display:none;">
                <div class="step-header">
                    <div class="step-number">2</div>
                    <div class="step-title">Upload Questions PDF</div>
                </div>
                <p class="step-desc">Upload a PDF containing questions to analyze.</p>
                <div id="q-upload-zone" class="upload-zone">
                    <p class="upload-text"><strong>Click to browse</strong> Question PDF</p>
                    <input type="file" id="q-file-input" accept=".pdf">
                </div>
                <div id="q-loading-spinner" class="loading-spinner">
                    <div class="spinner"></div>
                    <span class="loading-text">Extracting and answering questions...</span>
                </div>
            </div>
            
            <!-- ═══════════ STEP 3: ANSWERS ═══════════ -->
            <div id="step-ask" class="step-card chat-section" style="display:none;">
                <div class="step-header">
                    <div class="step-number">3</div>
                    <div class="step-title">Question Answers</div>
                </div>
                <div id="answers-list"></div>
            </div>
            
            <!-- ═══════════ STEP 4: GRAPHICS ═══════════ -->
            <div id="step-graph" class="step-card" style="display:none;">
                <div class="step-header">
                    <div class="step-number">4</div>
                    <div class="step-title">Analysis Graph</div>
                </div>
                <canvas id="myChart" width="400" height="200"></canvas>
            </div>
            <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
''')

# Rewrite logic: handleFiles should trigger Processing docs directly
# We will use regex or replace logic to overwrite script tag.
import re

new_script = """
        // ═══════════ STATE ═══════════
        let uploadedFiles = [];
        let isProcessed = false;

        // ═══════════ DOM REFS ═══════════
        const uploadZone = document.getElementById('upload-zone');
        const fileInput = document.getElementById('file-input');
        const fileListEl = document.getElementById('file-list');
        const qUploadZone = document.getElementById('q-upload-zone');
        const qFileInput = document.getElementById('q-file-input');
        const headerStatus = document.getElementById('header-status');
        const statusText = document.getElementById('status-text');

        // ═══════════ UPLOAD HANDLERS ═══════════
        uploadZone.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', () => {
            handleFiles(fileInput.files);
        });

        async function handleFiles(files) {
            uploadedFiles = [];
            for (const file of files) {
                if (file.type === 'application/pdf' && !uploadedFiles.find(f => f.name === file.name)) {
                    uploadedFiles.push(file);
                }
            }
            if(uploadedFiles.length > 0) {
                await processDocuments();
            }
        }

        async function processDocuments() {
            showAlert('upload-alert', 'Uploading and processing documents...', 'success');
            const formData = new FormData();
            uploadedFiles.forEach(f => formData.append('files', f));

            try {
                const uploadRes = await fetch('/upload', { method: 'POST', body: formData });
                if (!uploadRes.ok) throw new Error('Upload failed');
                
                showAlert('upload-alert', 'Documents uploaded. Processing (Extracting & Embedding)...', 'success');
                const ingestRes = await fetch('/ingest', { method: 'POST' });
                if (!ingestRes.ok) throw new Error('Processing failed');
                
                const data = await ingestRes.json();
                showAlert('upload-alert', `✅ Successfully processed ${data.documents.length} document(s).`, 'success');

                document.getElementById('step-process').style.display = 'block';
                headerStatus.className = 'header-status status-ready';
                statusText.textContent = `Ready`;
            } catch (err) {
                showAlert('upload-alert', `❌ ${err.message}`, 'error');
            }
        }
        
        qUploadZone.addEventListener('click', () => qFileInput.click());
        qFileInput.addEventListener('change', async () => {
            if (qFileInput.files.length > 0) {
                await askBatch(qFileInput.files[0]);
            }
        });
        
        async function askBatch(file) {
            document.getElementById('q-loading-spinner').style.display = 'flex';
            const formData = new FormData();
            formData.append('file', file);
            
            try {
                const res = await fetch('/ask_batch', { method: 'POST', body: formData });
                const data = await res.json();
                document.getElementById('q-loading-spinner').style.display = 'none';
                
                if (!res.ok) throw new Error('Failed to solve questions');
                
                document.getElementById('step-ask').style.display = 'block';
                const ansList = document.getElementById('answers-list');
                ansList.innerHTML = '';
                
                data.results.forEach((r, idx) => {
                    const div = document.createElement('div');
                    div.style.marginBottom = '1.5rem';
                    div.style.padding = '1rem';
                    div.style.border = '1px solid var(--border)';
                    div.style.borderRadius = 'var(--radius-sm)';
                    div.style.background = r.is_found ? 'var(--success-bg)' : 'var(--error-bg)';
                    div.innerHTML = `
                        <strong>Q: ${r.question}</strong><br><br>
                        A: ${r.answer}<br>
                        <em>Found in Document: ${r.is_found ? 'Yes' : 'No'} (${r.confidence}%)</em>
                    `;
                    ansList.appendChild(div);
                });
                
                // Show Graph
                document.getElementById('step-graph').style.display = 'block';
                const ctx = document.getElementById('myChart').getContext('2d');
                new Chart(ctx, {
                    type: 'pie',
                    data: {
                        labels: ['Present in PDF', 'Not Present in PDF'],
                        datasets: [{
                            data: [data.found, data.not_found],
                            backgroundColor: ['#10b981', '#ef4444']
                        }]
                    }
                });
                
            } catch (err) {
                document.getElementById('q-loading-spinner').style.display = 'none';
                alert('Error: ' + err.message);
            }
        }
        
        function showAlert(id, message, type) {
            const el = document.getElementById(id);
            if (!message) { el.style.display = 'none'; return; }
            el.textContent = message;
            el.className = 'alert alert-' + type;
            el.style.display = 'block';
        }
"""

script_pattern = re.compile(r'<script>.*?</script>', re.DOTALL)
html = script_pattern.sub('<script>' + new_script + '</script>', html)

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print("Updated index.html")
