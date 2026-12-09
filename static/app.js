window.addEventListener("DOMContentLoaded", () => {
    window.lucide?.createIcons();
    if (matchMedia("(max-width: 650px)").matches) {
        document.querySelector(".sidebar details")?.removeAttribute("open");
    }
    const toggle = document.querySelector("[data-toggle-password]");
    toggle?.addEventListener("click", () => {
        const password = document.querySelector("#password");
        const visible = password.type === "password";
        password.type = visible ? "text" : "password";
        toggle.textContent = visible ? toggle.dataset.hide : toggle.dataset.show;
        toggle.setAttribute("aria-pressed", String(visible));
    });
    const timer = document.querySelector("[data-timer]");
    if (timer) {
        const update = () => {
            const seconds = Math.max(0, Math.floor((Date.now() - Date.parse(timer.dataset.timer)) / 1000));
            timer.textContent = [Math.floor(seconds / 60), seconds % 60]
                .map(value => String(value).padStart(2, "0")).join(":");
        };
        update();
        setInterval(update, 1000);
    }
    const form = document.querySelector("form[data-autosave=true]");
    if (form) {
        let saves = Promise.resolve();
        form.addEventListener("change", event => {
            if (event.target.name !== "answer") return;
            const position = Number(form.elements.position.value);
            const answer = event.target.type === "checkbox"
                ? new FormData(form).getAll("answer") : event.target.value;
            const status = form.querySelector("[data-save-status]");
            saves = saves.then(async () => {
                try {
                    const response = await fetch("/api/tests/answer", {
                        method: "POST", keepalive: true,
                        headers: {"Content-Type": "application/json", "X-CSRFToken": form.elements.csrf_token.value},
                        body: JSON.stringify({attempt: Number(form.dataset.attempt), position, answer})
                    });
                    status.textContent = response.ok ? status.dataset.ok : status.dataset.error;
                } catch {
                    status.textContent = status.dataset.error;
                }
            });
        });
    }
    if (!window.Chart) return;
    for (const chart of document.querySelectorAll("[data-chart]")) {
        const type = chart.dataset.chartType || "line";
        const values = JSON.parse(chart.dataset.chart);
        const entries = type === "doughnut" ? values : Object.entries(values);
        const labels = chart.dataset.names ? chart.dataset.names.split("|") : entries.map(([name]) => name);
        new window.Chart(chart, {
            type,
            data: {labels, datasets: [{
                label: chart.dataset.label,
                data: entries.map(([, value]) => type === "doughnut" ? value : value.accuracy * 100),
                borderColor: "#2457a7",
                backgroundColor: type === "doughnut" ? ["#27865b", "#c84545"] : "#2457a7"
            }]},
            options: type === "doughnut" ? {} : {
                scales: {y: {min: 0, max: 100, ticks: {callback: value => value + "%"}}}
            }
        });
    }
});
