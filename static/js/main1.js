/**
 * RetinaHealth AI - Client Interaction & Dynamic Screening Controller
 */

$(document).ready(function () {
    
    // Setup Drag-and-Drop on Retinal Dropzone
    var dropzone = document.getElementById("dropzone-area");
    var fileInput = document.getElementById("imageUpload");

    if (dropzone && fileInput) {
        ["dragenter", "dragover"].forEach(function (eventName) {
            dropzone.addEventListener(eventName, function (e) {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add("dragover");
            }, false);
        });

        ["dragleave", "drop"].forEach(function (eventName) {
            dropzone.addEventListener(eventName, function (e) {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove("dragover");
            }, false);
        });

        dropzone.addEventListener("drop", function (e) {
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelection(e.dataTransfer.files[0]);
            }
        }, false);

        fileInput.addEventListener("change", function () {
            if (this.files && this.files[0]) {
                handleFileSelection(this.files[0]);
            }
        });
    }

    function handleFileSelection(file) {
        $("#file-name-display").text(file.name + " (" + (file.size / 1024).toFixed(1) + " KB)");
        var reader = new FileReader();
        reader.onload = function (e) {
            $("#imagePreviewImg").attr("src", e.target.result);
            $("#imagePreviewContainer").fadeIn(300);
        };
        reader.readAsDataURL(file);
    }

    // Prediction Form Submission Handler
    $("#prediction-form").on("submit", function (e) {
        e.preventDefault();

        if (!fileInput.files || fileInput.files.length === 0) {
            showError("Please select or drag-and-drop a retinal fundus photograph (.jpg, .jpeg, .png) before executing analysis.");
            return;
        }

        // Hide previous results & errors
        $("#error-alert").hide();
        $("#prediction-results").hide();
        
        // Update Step Progress
        $("#step-node-1").addClass("completed");
        $("#step-node-2").addClass("completed");
        $("#step-node-3").addClass("active");
        $("#step-node-4").removeClass("active completed");

        $("#loading-spinner").fadeIn(300);
        $("html, body").animate({ scrollTop: $("#loading-spinner").offset().top - 120 }, 400);

        // Serialize Form Data
        var formData = new FormData(this);

        // Ensure boolean checkboxes are explicitly sent as true/false strings
        var checkboxes = ["smoking", "diabetes_history", "hypertension_history", "family_history"];
        checkboxes.forEach(function (cb) {
            formData.set(cb, $("#" + cb).is(":checked") ? "true" : "false");
        });

        // Execute AJAX POST to /predict
        $.ajax({
            type: "POST",
            url: "/predict",
            data: formData,
            contentType: false,
            cache: false,
            processData: false,
            timeout: 90000,
            success: function (res) {
                $("#loading-spinner").hide();
                if (res.status === "success") {
                    $("#step-node-3").addClass("completed");
                    $("#step-node-4").addClass("active completed");
                    renderPredictionResults(res);
                } else {
                    $("#step-node-3").removeClass("active completed");
                    showError(res.message || "An unexpected error occurred during prediction.");
                }
            },
            error: function (xhr) {
                $("#loading-spinner").hide();
                $("#step-node-3").removeClass("active completed");
                var msg = "Clinical analysis failed. Please verify submitted patient vitals and image integrity.";
                if (xhr.responseJSON && xhr.responseJSON.message) {
                    msg = xhr.responseJSON.message;
                } else if (xhr.responseJSON && xhr.responseJSON.errors) {
                    msg = xhr.responseJSON.errors.join("<br>");
                }
                showError(msg);
            }
        });
    });

    function showError(htmlMsg) {
        $("#error-message-content").html(htmlMsg);
        $("#error-alert").fadeIn(300);
        $("html, body").animate({ scrollTop: $("#error-alert").offset().top - 100 }, 400);
    }

    function renderPredictionResults(data) {
        var ret = data.retinal_analysis || {};
        var cvd = data.cardiovascular_risk || {};
        var htn = data.hypertension_risk || {};
        var diab = data.diabetes_risk || {};
        var clin = data.clinical_data || {};
        var qual = data.quality_assessment || {};

        // 1. Executive Header & Report Link
        var patId = data.patient_id || clin.patient_id || "PATIENT";
        $("#res-patient-id").text("Clinical Screening Assessment: " + patId);
        $("#res-timestamp").text(data.timestamp || new Date().toLocaleString());

        if (data.report_url) {
            $("#btn-view-report").attr("href", data.report_url).show();
        } else {
            $("#btn-view-report").hide();
        }

        // 2. Image Quality Pre-Screening Card
        if (qual && qual.metrics) {
            $("#quality-grade").text(qual.quality_grade || "Adequate");
            $("#quality-grade").attr("class", "badge bg-" + (qual.is_valid ? "success" : "warning"));
            $("#quality-message").text(qual.message || "Photometric profile verified.");
            $("#quality-metrics-text").html(
                "<strong>Resolution:</strong> " + qual.metrics.width + "x" + qual.metrics.height + " px &bull; " +
                "<strong>Luminance:</strong> " + qual.metrics.mean_luminance + " &bull; " +
                "<strong>Contrast Index:</strong> " + qual.metrics.contrast_index
            );
            $("#quality-card").fadeIn(300);
        }

        // 3. 4-Stage Image Pipeline Visual Evidence
        var t = new Date().getTime();
        $("#res-orig-img").attr("src", (ret.orig_image_url || "/static/images/orig_image.jpg") + "?t=" + t);
        $("#res-prep-img").attr("src", (ret.preprocessed_image_url || "/static/images/preprocessed_image.jpg") + "?t=" + t);
        $("#res-em-img").attr("src", (ret.em_image_url || "/static/images/em_image.jpg") + "?t=" + t);
        $("#res-cam-img").attr("src", (ret.attention_image_url || ret.orig_image_url || "/static/images/attention_image.jpg") + "?t=" + t);

        // 4. Retinal Diagnosis & Softmax Breakdown
        $("#retinal-class-title").text(ret.class_label || "Analyzed");
        $("#retinal-class-desc").text(ret.description || "Microvascular Evaluation");
        $("#retinal-confidence").text("Confidence: " + (ret.confidence || 0) + "%");

        var probsHtml = "";
        var probKeys = [0, 1, 2, 3, 4];
        probKeys.forEach(function (k) {
            var item = ret.class_probabilities ? ret.class_probabilities[k] : null;
            if (item) {
                var p = item.probability || 0;
                var isPred = (k === ret.predicted_class);
                probsHtml += '<div class="d-flex justify-content-between small mb-1' + (isPred ? ' fw-bold text-primary' : ' text-muted') + '">';
                probsHtml += '<span>' + item.short + '</span><span>' + p + '%</span></div>';
                probsHtml += '<div class="progress med-progress mb-2" style="height: 5px;">';
                probsHtml += '<div class="progress-bar ' + (isPred ? 'bg-med-primary' : 'bg-secondary opacity-50') + '" style="width: ' + p + '%;"></div></div>';
            }
        });
        $("#retinal-probs-breakdown").html(probsHtml);

        // 5. Cardiovascular Risk Card
        var cvdProb = cvd.probability !== undefined ? cvd.probability : (cvd.risk_probability || 0);
        $("#cvd-risk-category").text(cvd.risk_category || "Evaluated");
        $("#cvd-probability").text(cvdProb + "%");
        $("#cvd-progress-bar").css("width", Math.min(cvdProb, 100) + "%");
        $("#cvd-progress-bar").attr("class", "progress-bar bg-" + (cvd.badge_class || "danger"));

        var cvdFactorsHtml = "";
        if (cvd.contributing_factors && cvd.contributing_factors.length > 0) {
            cvd.contributing_factors.forEach(function (f) {
                cvdFactorsHtml += '<li class="list-group-item px-0 py-1 border-0 small text-muted"><i class="bi bi-arrow-right-circle text-danger me-2"></i>' + f + '</li>';
            });
        } else {
            cvdFactorsHtml = '<li class="list-group-item px-0 py-1 border-0 small text-muted">Optimal clinical baseline.</li>';
        }
        $("#cvd-contributing-factors").html(cvdFactorsHtml);

        // 6. Hypertension Risk Card
        var htnProb = htn.probability !== undefined ? htn.probability : (htn.risk_probability || 0);
        var htnStage = htn.stage || htn.hypertension_stage || "Evaluated";
        $("#htn-stage").text(htnStage);
        $("#htn-probability").text(htnProb + "%");
        $("#htn-pulse-pressure").text((htn.pulse_pressure || 0) + " mmHg");
        $("#htn-map").text((htn.mean_arterial_pressure || 0) + " mmHg");
        
        var htnGuidance = htn.clinical_guidance || htn.recommendation || "Maintain healthy blood pressure.";
        $("#htn-recommendation").text(htnGuidance);
        $("#htn-recommendation").attr("class", "alert alert-" + (htn.badge_class || "warning") + " mb-0 small");

        // 7. Diabetes & Glycemic Risk Card
        var diabProb = diab.probability !== undefined ? diab.probability : (diab.risk_probability || 0);
        var diabCat = diab.risk_category || diab.glycemic_status || "Evaluated";
        $("#diab-status").text(diabCat);
        $("#diab-probability").text(diabProb + "%");
        $("#diab-progress-bar").css("width", Math.min(diabProb, 100) + "%");
        $("#diab-progress-bar").attr("class", "progress-bar bg-" + (diab.badge_class || "info"));

        var diabIndicatorsHtml = "";
        if (diab.homa_ir !== null && diab.homa_ir !== undefined) {
            diabIndicatorsHtml += '<li class="list-group-item px-0 py-1 border-0 small text-muted"><strong>HOMA-IR Index:</strong> ' + diab.homa_ir + ' (Target: &lt; 2.0)</li>';
        }
        diabIndicatorsHtml += '<li class="list-group-item px-0 py-1 border-0 small text-muted"><strong>Fasting Glucose:</strong> ' + clin.fasting_glucose + ' mg/dL</li>';
        diabIndicatorsHtml += '<li class="list-group-item px-0 py-1 border-0 small text-muted"><strong>HbA1c:</strong> ' + clin.hba1c + '%</li>';
        $("#diab-key-indicators").html(diabIndicatorsHtml);

        // 8. Verified Patient Clinical Inputs Recap Table
        var patientTbodyHtml = '<tr>' +
            '<td>' + (clin.age || 'N/A') + ' yrs</td>' +
            '<td>' + (clin.gender ? clin.gender.toUpperCase() : 'N/A') + '</td>' +
            '<td class="fw-bold">' + clin.sbp + ' / ' + clin.dbp + ' mmHg</td>' +
            '<td>' + clin.bmi + ' kg/m²</td>' +
            '<td>' + clin.fasting_glucose + ' mg/dL</td>' +
            '<td>' + clin.hba1c + '%</td>' +
            '<td>' + (clin.fasting_insulin || 'N/A') + ' µIU/mL</td>' +
            '<td>' + (clin.total_cholesterol || 'N/A') + ' mg/dL</td>' +
            '<td>' + (clin.smoking ? '<span class="badge bg-danger">Yes</span>' : '<span class="badge bg-success">No</span>') + '</td>' +
            '<td>' + (clin.family_history ? '<span class="badge bg-warning text-dark">Yes</span>' : '<span class="badge bg-secondary">No</span>') + '</td>' +
            '</tr>';
        $("#patient-summary-tbody").html(patientTbodyHtml);

        // 9. Update Overall Screening Summary Box
        $("#summary-retinal-grade").text(ret.class_label || "Analyzed");
        $("#summary-cvd-risk").text((cvd.risk_category || "Risk") + " (" + cvdProb + "%)");
        $("#summary-htn-stage").text(htnStage);
        $("#summary-diabetes-status").text(diabCat);

        // 10. Update Stepper Node 5 (Results)
        $("#step-node-4").addClass("completed");
        $("#step-node-5").addClass("active completed");

        // 11. Reveal Results View
        $("#prediction-results").fadeIn(500);
        $("html, body").animate({
            scrollTop: $("#prediction-results").offset().top - 80
        }, 600);
    }
});