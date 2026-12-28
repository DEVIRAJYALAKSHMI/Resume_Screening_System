
const resumeFile = document.getElementById("resumeFile");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusMessage = document.getElementById("statusMessage");
const results = document.getElementById("results");

const predictedCategory = document.getElementById("predictedCategory");
const jobRecommendations = document.getElementById("jobRecommendations");

analyzeBtn.addEventListener("click", async () => {

    const file = resumeFile.files[0];

    // Check file selection
    if (!file) {
        statusMessage.textContent = "Please select a PDF resume!";
        statusMessage.style.color = "red";
        return;
    }

    // Check PDF format
    if (!file.name.toLowerCase().endsWith(".pdf")) {
        statusMessage.textContent = "Only PDF files are allowed!";
        statusMessage.style.color = "red";
        return;
    }

    // Prepare form data
    const formData = new FormData();
    formData.append("file", file);

    try {
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "Analyzing...";
        statusMessage.textContent = "Please wait. Analyzing your resume...";
        statusMessage.style.color = "#4f46e5";

        results.hidden = true;

        // Connect to FastAPI
        const response = await fetch(
            "https://resume-screening-backend-ksnl.onrender.com/api/analyze-resume",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Resume analysis failed.");
        }

        // Display predicted category
        predictedCategory.textContent = data.predicted_category;

        // Display job recommendations
        jobRecommendations.innerHTML = "";

        data.recommendations.forEach((job, index) => {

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
                    Match: ${Number(job.match_percentage).toFixed(2)}%
                </p>

                <p class="skill-heading">Matching Skills</p>
                <div class="skill-list">
                    ${matchingHTML}
                </div>

                <p class="skill-heading">Missing Skills</p>
                <div class="skill-list">
                    ${missingHTML}
                </div>
            `;

            jobRecommendations.appendChild(jobCard);
        });

        results.hidden = false;

        statusMessage.textContent = "Resume analyzed successfully!";
        statusMessage.style.color = "green";

    } catch (error) {

        statusMessage.textContent = error.message;
        statusMessage.style.color = "red";

        console.error("Error:", error);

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
