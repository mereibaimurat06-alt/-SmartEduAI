import assert from "node:assert/strict";
import {mkdir, writeFile} from "node:fs/promises";

const base = "http://127.0.0.1:5000";
const pages = await fetch("http://127.0.0.1:9222/json/list").then(response => response.json());
const tab = pages.find(page => page.type === "page");
const socket = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, {once: true});
    socket.addEventListener("error", reject, {once: true});
});
const pending = new Map();
const failures = [];
let id = 0;
socket.addEventListener("message", event => {
    const data = JSON.parse(event.data);
    if (data.id) {
        const resolve = pending.get(data.id);
        pending.delete(data.id);
        resolve?.(data);
    }
    if (data.method === "Runtime.exceptionThrown") failures.push(data.params.exceptionDetails.text);
});
function send(method, params = {}) {
    const current = ++id;
    return new Promise((resolve, reject) => {
        pending.set(current, data => data.error ? reject(data.error) : resolve(data.result));
        socket.send(JSON.stringify({id: current, method, params}));
    });
}
async function evaluate(expression) {
    const value = await send("Runtime.evaluate", {expression, returnByValue: true});
    if (value.exceptionDetails) throw Error(value.exceptionDetails.exception.description);
    return value.result.value;
}
async function until(expression) {
    for (let tries = 0; tries < 60; tries++) {
        if (await evaluate(expression)) return;
        await new Promise(resolve => setTimeout(resolve, 250));
    }
    throw Error("Timed out: " + expression);
}
async function go(route, expect) {
    await send("Page.navigate", {url: base + route});
    await until("document.readyState === 'complete' && (" + expect + ")");
}
async function checkWidth(width, height) {
    await send("Emulation.setDeviceMetricsOverride", {width, height, deviceScaleFactor: 1, mobile: false});
    assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
}
await send("Page.enable");
await send("Runtime.enable");
await go("/", "!!document.querySelector('.hero')");
await until("document.querySelector('.hero-image img').naturalWidth > 0");
await checkWidth(1440, 900);
await mkdir("reports/browser", {recursive: true});
const screenshot = await send("Page.captureScreenshot", {format: "png"});
await writeFile("reports/browser/home-desktop.png", Buffer.from(screenshot.data, "base64"));
await checkWidth(390, 844);
await go("/", "!!document.querySelector('.hero')");
const mobile = await send("Page.captureScreenshot", {format: "png"});
await writeFile("reports/browser/home-mobile.png", Buffer.from(mobile.data, "base64"));
await go("/login", "!!document.querySelector('#password')");
await evaluate(`document.querySelector('[name=email]').value = 'student@smartedu.test';
document.querySelector('[name=password]').value = ${JSON.stringify(process.env.DEMO_PASSWORD)};
document.querySelector('main form').requestSubmit(); true`);
await until("location.pathname === '/dashboard' && !!document.querySelector('.stats')");
assert.equal(await evaluate("document.querySelector('.sidebar details').open"), false);
await evaluate("document.querySelector('.languages button[value=kk]').click(); true");
await until("document.documentElement.lang === 'kk'");
await go("/lessons/fractions", "!!document.querySelector('.lesson')");
await evaluate("document.querySelector('form [value=diagnostic]').form.requestSubmit(); true");
await until("document.readyState === 'complete' && !!document.querySelector('form[data-autosave=true] input[type=radio]')");
await evaluate("document.querySelector('input[type=radio]').click(); true");
await until("document.querySelector('[data-save-status]').textContent.length > 0");
assert.equal(await evaluate("document.querySelector('[data-save-status]').textContent === document.querySelector('[data-save-status]').dataset.ok"), true);
await evaluate("document.querySelector('.languages button[value=en]').click(); true");
await until("document.readyState === 'complete' && document.documentElement.lang === 'en' && !!document.querySelector('input[type=radio]:checked')");
await checkWidth(390, 844);
await evaluate("document.querySelector('form[action$=\"/finish\"]').requestSubmit(); true");
await until("location.pathname.endsWith('/results')");
await go("/results", "!!document.querySelector('[data-chart]')");
await until("!!window.Chart?.getChart(document.querySelector('[data-chart]'))");
assert.deepEqual(failures, []);
console.log("Edge smoke passed: desktop and mobile layout, hero image, login, lesson, diagnostic test, autosave, language persistence, results chart, no uncaught JavaScript exceptions.");
socket.close();
