// 前端逻辑：上传 → 调后端 → Canvas 叠加渲染。
// 坐标系：后端 JSON 与 Canvas 同为左上角原点，直接绘制，无需翻转。

const fileInput = document.getElementById('fileInput');
const minLineLength = document.getElementById('minLineLength');
const detectBtn = document.getElementById('detectBtn');
const downloadBtn = document.getElementById('downloadBtn');
const statusEl = document.getElementById('status');
const summaryEl = document.getElementById('summary');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

const COLOR = { outer_wall: '#ef4444', inner_wall: '#3b82f6' };
let lastResult = null;

detectBtn.addEventListener('click', runDetect);
downloadBtn.addEventListener('click', downloadJson);

async function runDetect() {
    const file = fileInput.files[0];
    if (!file) {
        setStatus('请先选择文件', true);
        return;
    }

    const form = new FormData();
    form.append('file', file);
    form.append('minLineLength', minLineLength.value || '40');

    setStatus('识别中…');
    detectBtn.disabled = true;
    downloadBtn.disabled = true;

    try {
        const resp = await fetch('/api/walls/detect', { method: 'POST', body: form });
        const data = await resp.json();
        if (!resp.ok) {
            throw new Error(data.error || ('HTTP ' + resp.status));
        }
        lastResult = data;
        await render(file, data);
        const outer = data.walls.filter(w => w.type === 'outer_wall').length;
        summaryEl.textContent = `共 ${data.walls.length} 段（外墙 ${outer} / 内墙 ${data.walls.length - outer}）`;
        setStatus('完成');
        downloadBtn.disabled = false;
    } catch (e) {
        setStatus('失败：' + e.message, true);
    } finally {
        detectBtn.disabled = false;
    }
}

// 在原图（位图）或白底（PDF）上叠加墙体线段
function render(file, data) {
    return new Promise((resolve) => {
        canvas.width = data.image_width;
        canvas.height = data.image_height;

        // 统一固定线宽（暂不按厚度区分），随图尺寸略缩放以保持视觉一致
        const lineW = Math.max(3, Math.round(data.image_width / 400));
        const drawWalls = () => {
            ctx.lineCap = 'round';
            for (const w of data.walls) {
                ctx.strokeStyle = COLOR[w.type] || '#10b981';
                ctx.lineWidth = lineW;
                ctx.globalAlpha = 0.85;
                ctx.beginPath();
                ctx.moveTo(w.start.x, w.start.y);
                ctx.lineTo(w.end.x, w.end.y);
                ctx.stroke();
            }
            ctx.globalAlpha = 1;
            resolve();
        };

        if (file.type.startsWith('image/')) {
            const img = new Image();
            img.onload = () => {
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                drawWalls();
                URL.revokeObjectURL(img.src);
            };
            img.src = URL.createObjectURL(file);
        } else {
            // PDF 等非位图：用白底承托识别结果
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            drawWalls();
        }
    });
}

function downloadJson() {
    if (!lastResult) return;
    const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'walls.json';
    a.click();
    URL.revokeObjectURL(a.href);
}

function setStatus(msg, isError) {
    statusEl.textContent = msg;
    statusEl.style.color = isError ? '#dc2626' : '#6b7280';
}
