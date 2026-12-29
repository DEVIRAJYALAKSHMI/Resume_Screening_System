const resumeFile = document.getElementById("resumeFile");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusMessage = document.getElementById("statusMessage");
const results = document.getElementById("results");

const predictedCategory = document.getElementById("predictedCategory");
const jobRecommendations = document.getElementById("jobRecommendations");

const API_URL =
    "https://resume-screening-backend-ksnl.onrender.com/api/analyze-resume";

analyzeBtn.addEventListener("click", async () => {

    const file = resumeFile.files[0];

    if (!file) {
        statusMessage.textContent = "Please select a PDF resume!";
        statusMessage.style.color = "red";
        return;
    }

    if (!file.name.toLowerCase().endsWith(".pdf")) {
        statusMessage.textContent = "Only PDF files are allowed!";
        statusMessage.style.color = "red";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "Analyzing...";

        statusMessage.textContent =
            "Please wait. Analyzing your resume...";

        statusMessage.style.color = "#4f46e5";
        results.hidden = true;

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error(
                `Server returned an invalid response. Status: ${response.status}`
            );
        }

        if (!response.ok) {
            throw new Error(
                data.detail || `Server error: ${response.status}`
            );
        }

        predictedCategory.textContent =
            data.predicted_category || "Not available";

        jobRecommendations.innerHTML = "";

        (data.recommendations || []).forEach((job, index) => {

            const matchingSkills = job.matching_skills || [];
            const missingSkills = job.missing_skills || [];

            const matchingHTML = matchingSkills.length
                ? matchingSkills.map(skill =>
                    `<span class="skill">${escapeHTML(skill)}</span>`
                  ).join("")
                : "<span>No matching skills</span>";

            const missingHTML = missingSkills.length
                ? missingSkills.map(skill =>
                    `<span class="skill missing">${escapeHTML(skill)}</span>`
                  ).join("")
                : "<span>No missing skills</span>";

            const jobCard = document.createElement("div");
            jobCard.className = "job-card";

            jobCard.innerHTML = `
                <h3>${index + 1}. ${escapeHTML(job.job_title)}</h3>

                <p class="category">
                    Category: ${escapeHTML(job.category)}
                </p>

                <p class="match">
                    Match: ${Number(job.match_percentage || 0).toFixed(2)}%
                </p>

                <p class="skill-heading">Matching Skills</p>
                <div class="skill-list">${matchingHTML}</div>

                <p class="skill-heading">Missing Skills</p>
                <div class="skill-list">${missingHTML}</div>
            `;

            jobRecommendations.appendChild(jobCard);
        });

        results.hidden = false;

        statusMessage.textContent =
            "Resume analyzed successfully!";

        statusMessage.style.color = "green";

    } catch (error) {

        console.error("Resume Analysis Error:", error);

        statusMessage.textContent = error.message;
        statusMessage.style.color = "red";

    } finally {

        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Analyze Resume";
    }
});

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[character]);
}
