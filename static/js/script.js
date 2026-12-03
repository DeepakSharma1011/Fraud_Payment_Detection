(() => {
    const sidebar = document.getElementById("sidebar");
    const menuToggle = document.getElementById("menuToggle");
    const sidebarClose = document.getElementById("sidebarClose");

    if (menuToggle && sidebar) {
        menuToggle.addEventListener("click", () => sidebar.classList.add("open"));
    }
    if (sidebarClose && sidebar) {
        sidebarClose.addEventListener("click", () => sidebar.classList.remove("open"));
    }

    function showToast(message) {
        const container = document.getElementById("toastContainer");
        if (!container) return;
        const el = document.createElement("div");
        el.className = "toast";
        el.textContent = message;
        container.appendChild(el);
        setTimeout(() => el.remove(), 3500);
    }

    // Tab switching on /predict
    const tabBtns = document.querySelectorAll(".tab-btn");
    tabBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
            tabBtns.forEach((b) => b.classList.remove("active"));
            document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
            btn.classList.add("active");
            const target = document.getElementById(btn.dataset.tab);
            if (target) target.classList.add("active");
        });
    });

    // Load sample transaction into form
    document.querySelectorAll(".sample-load-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            try {
                const sample = JSON.parse(btn.dataset.sample);
                Object.entries(sample).forEach(([key, val]) => {
                    const input = document.getElementById(`feat_${key}`);
                    if (input) {
                        input.value = val;
                        input.classList.remove("invalid");
                    }
                    const errEl = document.getElementById(`err_${key}`);
                    if (errEl) errEl.textContent = "";
                });
                showToast("Loaded dataset sample values into form.");
            } catch (err) {
                showToast("Unable to parse sample features.");
            }
        });
    });

    // Single Transaction Prediction Form
    const singleForm = document.getElementById("singlePredictForm");
    const resetBtn = document.getElementById("resetFormBtn");
    if (resetBtn && singleForm) {
        resetBtn.addEventListener("click", () => {
            singleForm.reset();
            document.querySelectorAll(".field-error").forEach((el) => (el.textContent = ""));
            document.querySelectorAll(".feature-input").forEach((el) => el.classList.remove("invalid"));
            const formErr = document.getElementById("singleFormError");
            if (formErr) formErr.classList.add("hidden");
            const resCard = document.getElementById("singleResultCard");
            if (resCard) resCard.classList.add("hidden");
        });
    }

    if (singleForm) {
        singleForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const formErr = document.getElementById("singleFormError");
            const loading = document.getElementById("singleLoading");
            const resCard = document.getElementById("singleResultCard");
            formErr.classList.add("hidden");

            const payload = {};
            let hasError = false;
            document.querySelectorAll(".feature-input").forEach((input) => {
                const name = input.name;
                const errEl = document.getElementById(`err_${name}`);
                const raw = input.value.trim();
                const num = Number(raw);
                if (raw === "" || Number.isNaN(num) || !Number.isFinite(num)) {
                    input.classList.add("invalid");
                    if (errEl) errEl.textContent = "Required numeric";
                    hasError = true;
                } else if ((name === "Time" || name === "Amount") && num < 0) {
                    input.classList.add("invalid");
                    if (errEl) errEl.textContent = "Must be >= 0";
                    hasError = true;
                } else {
                    input.classList.remove("invalid");
                    if (errEl) errEl.textContent = "";
                    payload[name] = num;
                }
            });

            if (hasError) {
                formErr.textContent = "Please fix the highlighted numeric feature inputs before predicting.";
                formErr.classList.remove("hidden");
                return;
            }

            loading.classList.remove("hidden");
            resCard.classList.add("hidden");

            try {
                const resp = await fetch("/api/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
                const data = await resp.json();
                loading.classList.add("hidden");

                if (!resp.ok) {
                    formErr.textContent = data.error || "Prediction failed.";
                    formErr.classList.remove("hidden");
                    return;
                }

                document.getElementById("resTxnCode").textContent = data.transaction_code;
                document.getElementById("resLabelHeading").textContent = `${data.prediction_label} Transaction`;
                document.getElementById("resFraudScore").textContent = Number(data.fraud_score).toFixed(4);
                document.getElementById("resThreshold").textContent = Number(data.threshold_used).toFixed(2);
                document.getElementById("resAmount").textContent = `$${Number(data.transaction_amount).toFixed(2)}`;
                document.getElementById("resModelName").textContent = data.model_name;
                document.getElementById("resScoreNote").textContent = data.score_note;

                const badge = document.getElementById("resStatusBadge");
                badge.textContent = data.prediction_label;
                badge.className = `status-badge ${data.predicted_class === 1 ? "badge-fraud" : "badge-genuine"}`;

                const warnBanner = document.getElementById("resWarningBanner");
                warnBanner.textContent = data.warning_message;
                warnBanner.className = `alert-banner ${data.predicted_class === 1 ? "alert-danger" : "alert-success"}`;

                resCard.classList.remove("hidden");
                showToast(`Prediction saved: ${data.prediction_label}`);
            } catch (err) {
                loading.classList.add("hidden");
                formErr.textContent = `Network error: ${err.message}`;
                formErr.classList.remove("hidden");
            }
        });
    }

    // Batch CSV / Excel Upload
    const batchForm = document.getElementById("batchUploadForm");
    if (batchForm) {
        const fileInput = document.getElementById("batchCsvFile");
        const uploadZone = document.getElementById("uploadZone");
        const browseBtn = document.getElementById("browseBatchFileBtn");
        const selectedFileInfo = document.getElementById("selectedFileInfo");
        const batchErr = document.getElementById("batchFormError");
        let selectedBatchFile = null;
        let dragDepth = 0;

        function formatBytes(bytes) {
            if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes} B`;
            const kb = bytes / 1024;
            if (kb < 1024) return `${kb.toFixed(1)} KB`;
            return `${(kb / 1024).toFixed(2)} MB`;
        }

        function updateSelectedFile(file) {
            selectedBatchFile = file || null;
            if (batchErr) batchErr.classList.add("hidden");
            if (!selectedFileInfo) return;
            if (selectedBatchFile) {
                selectedFileInfo.textContent = `Selected: ${selectedBatchFile.name} (${formatBytes(selectedBatchFile.size)})`;
                selectedFileInfo.classList.remove("hidden");
            } else {
                selectedFileInfo.textContent = "";
                selectedFileInfo.classList.add("hidden");
            }
        }

        function extractDroppedFile(dataTransfer) {
            if (!dataTransfer) return null;
            if (dataTransfer.files && dataTransfer.files.length > 0) {
                return dataTransfer.files[0];
            }
            if (dataTransfer.items && dataTransfer.items.length > 0) {
                for (const item of dataTransfer.items) {
                    if (item.kind === "file") {
                        const file = item.getAsFile();
                        if (file) return file;
                    }
                }
            }
            return null;
        }

        if (fileInput) {
            fileInput.addEventListener("change", () => {
                updateSelectedFile(fileInput.files && fileInput.files[0]);
            });
        }

        if (browseBtn && fileInput) {
            browseBtn.addEventListener("click", (e) => {
                e.preventDefault();
                e.stopPropagation();
                fileInput.click();
            });
        }

        if (uploadZone && fileInput) {
            // Prevent browser from opening dropped files if dropped near the upload zone
            ["dragover", "drop"].forEach((evtName) => {
                document.addEventListener(evtName, (e) => {
                    e.preventDefault();
                });
            });

            uploadZone.addEventListener("click", (e) => {
                if (e.target !== fileInput && e.target !== browseBtn) {
                    fileInput.click();
                }
            });

            uploadZone.addEventListener("dragenter", (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragDepth += 1;
                if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
                uploadZone.classList.add("drag-over");
            });

            uploadZone.addEventListener("dragover", (e) => {
                e.preventDefault();
                e.stopPropagation();
                if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
                uploadZone.classList.add("drag-over");
            });

            uploadZone.addEventListener("dragleave", (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragDepth = Math.max(0, dragDepth - 1);
                if (dragDepth === 0) {
                    uploadZone.classList.remove("drag-over");
                }
            });

            uploadZone.addEventListener("drop", (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragDepth = 0;
                uploadZone.classList.remove("drag-over");

                const file = extractDroppedFile(e.dataTransfer);
                if (!file) {
                    if (batchErr) {
                        batchErr.textContent = "Could not read dropped file. Please try Choose File.";
                        batchErr.classList.remove("hidden");
                    }
                    return;
                }
                try {
                    const dt = new DataTransfer();
                    dt.items.add(file);
                    fileInput.files = dt.files;
                } catch (_err) {
                    // Fallback to selectedBatchFile when DataTransfer assignment is unsupported
                }
                updateSelectedFile(file);
                showToast(`File ready: ${file.name}`);
            });
        }

        batchForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const loading = document.getElementById("batchLoading");
            const resultBox = document.getElementById("batchResultBox");

            batchErr.classList.add("hidden");
            const fileToUpload = selectedBatchFile || (fileInput && fileInput.files && fileInput.files[0]);
            if (!fileToUpload) {
                batchErr.textContent = "Please choose or drop a .csv or .xlsx file first.";
                batchErr.classList.remove("hidden");
                return;
            }

            const formData = new FormData();
            formData.append("file", fileToUpload, fileToUpload.name);

            loading.classList.remove("hidden");
            resultBox.classList.add("hidden");

            try {
                const resp = await fetch("/api/predict-batch", {
                    method: "POST",
                    body: formData,
                });
                const rawText = await resp.text();
                let data = null;
                try {
                    data = rawText ? JSON.parse(rawText) : {};
                } catch (_jsonErr) {
                    data = null;
                }
                loading.classList.add("hidden");

                if (!resp.ok) {
                    const fallbackMsg = `Batch prediction failed (HTTP ${resp.status}).`;
                    batchErr.textContent = (data && data.error) ? data.error : fallbackMsg;
                    batchErr.classList.remove("hidden");
                    return;
                }
                if (!data) {
                    batchErr.textContent = "Server returned an unexpected non-JSON response.";
                    batchErr.classList.remove("hidden");
                    return;
                }

                document.getElementById("batchCodeVal").textContent = data.batch_code;
                document.getElementById("batchTotalVal").textContent = data.total_rows;
                document.getElementById("batchGenuineVal").textContent = data.genuine_count;
                document.getElementById("batchFraudVal").textContent = data.fraud_count;
                document.getElementById("batchDownloadLink").href = data.download_url;

                const tbody = document.querySelector("#batchPreviewTable tbody");
                tbody.innerHTML = "";
                data.preview.forEach((row) => {
                    const tr = document.createElement("tr");
                    const isFraud = Number(row["Predicted Class"]) === 1;
                    tr.innerHTML = `
                        <td><code>${row["Transaction ID"]}</code></td>
                        <td>${Number(row["Time"]).toFixed(1)}</td>
                        <td>$${Number(row["Amount"]).toFixed(2)}</td>
                        <td>${row["Predicted Class"]}</td>
                        <td><span class="status-badge ${isFraud ? "badge-fraud" : "badge-genuine"}">${row["Prediction Label"]}</span></td>
                        <td>${Number(row["Fraud Score"]).toFixed(4)}</td>
                    `;
                    tbody.appendChild(tr);
                });

                resultBox.classList.remove("hidden");
                showToast(`Batch ${data.batch_code} complete (${data.total_rows} rows).`);
            } catch (err) {
                loading.classList.add("hidden");
                batchErr.textContent = `Upload error: ${err.message}`;
                batchErr.classList.remove("hidden");
            }
        });
    }

    // Clear Transaction History
    const clearHistoryBtn = document.getElementById("clearHistoryBtn");
    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener("click", async () => {
            if (!window.confirm("Are you sure you want to permanently clear all SQLite prediction history?")) {
                return;
            }
            try {
                const resp = await fetch("/api/history/clear", { method: "POST" });
                if (resp.ok) {
                    window.location.reload();
                } else {
                    showToast("Failed to clear history.");
                }
            } catch (err) {
                showToast(`Error: ${err.message}`);
            }
        });
    }

    // Analytics Page Chart.js Initializer
    window.initAnalyticsCharts = async () => {
        try {
            const resp = await fetch("/api/analytics-data");
            const data = await resp.json();

            const ratioCtx = document.getElementById("fraudRatioChart");
            if (ratioCtx && window.Chart) {
                new Chart(ratioCtx, {
                    type: "doughnut",
                    data: {
                        labels: ["Genuine Predictions", "Fraudulent Predictions"],
                        datasets: [{
                            data: [data.prediction_counts.genuine, data.prediction_counts.fraud],
                            backgroundColor: ["#10b981", "#ef4444"],
                            borderColor: "#0f172a",
                            borderWidth: 2,
                        }],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { labels: { color: "#e2e8f0" } } },
                    },
                });
            }

            const amtCtx = document.getElementById("amountDistChart");
            if (amtCtx && window.Chart) {
                new Chart(amtCtx, {
                    type: "bar",
                    data: {
                        labels: data.amount_distribution.labels,
                        datasets: [
                            {
                                label: "All Logged Transactions",
                                data: data.amount_distribution.all_counts,
                                backgroundColor: "rgba(59, 130, 246, 0.75)",
                            },
                            {
                                label: "Flagged Fraud",
                                data: data.amount_distribution.fraud_counts,
                                backgroundColor: "rgba(239, 68, 68, 0.85)",
                            },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            x: { ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.1)" } },
                            y: { ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.1)" } },
                        },
                        plugins: { legend: { labels: { color: "#e2e8f0" } } },
                    },
                });
            }

            const compCtx = document.getElementById("modelComparisonChart");
            if (compCtx && window.Chart && data.model_comparison.length > 0) {
                new Chart(compCtx, {
                    type: "bar",
                    data: {
                        labels: data.model_comparison.map((m) => m.model_name),
                        datasets: [
                            { label: "Precision", data: data.model_comparison.map((m) => m.precision), backgroundColor: "#3b82f6" },
                            { label: "Recall", data: data.model_comparison.map((m) => m.recall), backgroundColor: "#10b981" },
                            { label: "F1 Score", data: data.model_comparison.map((m) => m.f1_score), backgroundColor: "#f59e0b" },
                            { label: "PR-AUC", data: data.model_comparison.map((m) => m.pr_auc), backgroundColor: "#06b6d4" },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: { min: 0, max: 1, ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.1)" } },
                            x: { ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.1)" } },
                        },
                        plugins: { legend: { labels: { color: "#e2e8f0" } } },
                    },
                });
            }
        } catch (err) {
            showToast("Could not load analytics data.");
        }
    };
})();
