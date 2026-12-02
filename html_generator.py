"""
HTML Calibration Tool Generator
Generates a standalone, single-file HTML+JS tool to calibrate two distance lines on a video frame.
"""

import json
from pathlib import Path


def generate_calibration_html(image_filename: str, output_json_filename: str) -> str:
    """
    Returns the complete HTML content for the interactive calibration page.
    The page loads image_filename, allows drawing two lines, prompts for distance,
    and downloads output_json_filename.
    """
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Speed Camera Calibration - {image_filename}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background: #1e1e24;
            color: #f0f0f0;
            display: flex;
            flex-direction: column;
            align-items: center;
        }}
        h1 {{
            margin-top: 0;
            font-size: 1.5rem;
        }}
        .controls {{
            background: #2b2b36;
            padding: 15px 25px;
            border-radius: 8px;
            margin-bottom: 15px;
            display: flex;
            gap: 20px;
            align-items: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            flex-wrap: wrap;
        }}
        .instruction {{
            font-weight: 500;
            color: #ffd166;
        }}
        .btn {{
            background: #06d6a0;
            color: #0d1b2a;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }}
        .btn:hover {{
            background: #05b888;
        }}
        .btn-reset {{
            background: #ef476f;
            color: white;
        }}
        .btn-reset:hover {{
            background: #d63d63;
        }}
        input[type="number"] {{
            padding: 8px 12px;
            border-radius: 4px;
            border: 1px solid #444;
            background: #181820;
            color: #fff;
            width: 100px;
        }}
        #canvas-container {{
            position: relative;
            max-width: 95vw;
            max-height: 80vh;
            border: 2px solid #444;
            border-radius: 6px;
            overflow: hidden;
            display: inline-block;
            box-shadow: 0 8px 24px rgba(0,0,0,0.5);
            background: #000;
        }}
        canvas {{
            display: block;
            cursor: crosshair;
            max-width: 95vw;
            max-height: 80vh;
            object-fit: contain;
        }}
        .legend {{
            margin-top: 10px;
            display: flex;
            gap: 20px;
            font-size: 0.9rem;
        }}
        .badge {{
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: bold;
        }}
        .badge-line1 {{ background: #06d6a0; color: #000; }}
        .badge-line2 {{ background: #118ab2; color: #fff; }}
    </style>
</head>
<body>
    <h1>Speed Camera Calibration</h1>
    
    <div class="controls">
        <span id="instruction" class="instruction">Click 2 points to draw Line 1 (entry/first reference line)</span>
        
        <div>
            <label for="distance">Real distance (meters): </label>
            <input type="number" id="distance" step="0.1" min="0.1" value="10.0">
        </div>

        <button id="btn-reset" class="btn btn-reset" onclick="resetLines()">Reset Lines</button>
        <button id="btn-done" class="btn" onclick="saveConfiguration()" disabled>Done & Download JSON</button>
    </div>

    <div id="canvas-container">
        <canvas id="canvas"></canvas>
    </div>

    <div class="legend">
        <span><span class="badge badge-line1">Line 1</span> First reference line</span>
        <span><span class="badge badge-line2">Line 2</span> Second reference line</span>
    </div>

    <script>
        const imageSrc = "{image_filename}";
        const outputFilename = "{output_json_filename}";
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const instructionElem = document.getElementById('instruction');
        const btnDone = document.getElementById('btn-done');
        const distanceInput = document.getElementById('distance');

        const img = new Image();
        img.src = imageSrc;

        let points = []; // Array of points {{x, y}} in original image coordinate space
        let currentMousePos = null;

        img.onload = () => {{
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
            redraw();
        }};

        function getImageCoordinates(event) {{
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            return {{
                x: Math.round((event.clientX - rect.left) * scaleX),
                y: Math.round((event.clientY - rect.top) * scaleY)
            }};
        }}

        canvas.addEventListener('mousemove', (e) => {{
            if (points.length < 4) {{
                currentMousePos = getImageCoordinates(e);
                redraw();
            }}
        }});

        canvas.addEventListener('mouseleave', () => {{
            currentMousePos = null;
            redraw();
        }});

        canvas.addEventListener('click', (e) => {{
            if (points.length >= 4) return;
            const pt = getImageCoordinates(e);
            points.push(pt);
            updateStatus();
            redraw();
        }});

        function updateStatus() {{
            if (points.length === 0) {{
                instructionElem.textContent = "Click 2 points to draw Line 1 (first reference line)";
                btnDone.disabled = true;
            }} else if (points.length === 1) {{
                instructionElem.textContent = "Click the end point for Line 1";
                btnDone.disabled = true;
            }} else if (points.length === 2) {{
                instructionElem.textContent = "Click 2 points to draw Line 2 (second reference line)";
                btnDone.disabled = true;
            }} else if (points.length === 3) {{
                instructionElem.textContent = "Click the end point for Line 2";
                btnDone.disabled = true;
            }} else if (points.length === 4) {{
                instructionElem.textContent = "Lines set! Verify distance in meters and click 'Done & Download JSON'";
                btnDone.disabled = false;
            }}
        }}

        function resetLines() {{
            points = [];
            currentMousePos = null;
            updateStatus();
            redraw();
        }}

        function drawLine(p1, p2, color, label) {{
            ctx.strokeStyle = color;
            ctx.lineWidth = Math.max(3, Math.round(canvas.width / 400));
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();

            // Draw endpoints
            ctx.fillStyle = color;
            const r = Math.max(5, Math.round(canvas.width / 300));
            ctx.beginPath();
            ctx.arc(p1.x, p1.y, r, 0, 2 * Math.PI);
            ctx.arc(p2.x, p2.y, r, 0, 2 * Math.PI);
            ctx.fill();

            // Label
            const midX = (p1.x + p2.x) / 2;
            const midY = (p1.y + p2.y) / 2;
            ctx.font = `bold ${{Math.max(16, Math.round(canvas.width / 80))}}px sans-serif`;
            ctx.fillStyle = "#ffffff";
            ctx.shadowColor = "#000000";
            ctx.shadowBlur = 6;
            ctx.fillText(label, midX + 10, midY - 10);
            ctx.shadowBlur = 0;
        }}

        function redraw() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);

            // Draw line 1
            if (points.length >= 2) {{
                drawLine(points[0], points[1], "#06d6a0", "Line 1");
            }} else if (points.length === 1 && currentMousePos) {{
                drawLine(points[0], currentMousePos, "#06d6a0", "Line 1");
            }}

            // Draw line 2
            if (points.length === 4) {{
                drawLine(points[2], points[3], "#118ab2", "Line 2");
            }} else if (points.length === 3 && currentMousePos) {{
                drawLine(points[2], currentMousePos, "#118ab2", "Line 2");
            }}
        }}

        function saveConfiguration() {{
            if (points.length !== 4) return;
            const distance = parseFloat(distanceInput.value);
            if (isNaN(distance) || distance <= 0) {{
                alert("Please enter a valid positive distance in meters.");
                return;
            }}

            const config = {{
                image: imageSrc,
                width: canvas.width,
                height: canvas.height,
                distance_meters: distance,
                line1: [
                    [points[0].x, points[0].y],
                    [points[1].x, points[1].y]
                ],
                line2: [
                    [points[2].x, points[2].y],
                    [points[3].x, points[3].y]
                ]
            }};

            const blob = new Blob([JSON.stringify(config, null, 2)], {{ type: 'application/json;charset=utf-8' }});
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob);
            link.download = outputFilename;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            
            instructionElem.textContent = `Saved! Move ${{outputFilename}} to the video directory and run the program again.`;
        }}
    </script>
</body>
</html>
"""
    return html_content


def create_calibration_files(video_path: Path, reference_frame) -> tuple[Path, Path]:
    """
    Saves reference_frame as video.jpg and writes video.html.
    Returns (image_path, html_path).
    """
    import cv2

    image_path = video_path.with_suffix(".jpg")
    html_path = video_path.with_suffix(".html")
    json_filename = video_path.with_suffix(".json").name

    # Save reference frame image
    cv2.imwrite(str(image_path), reference_frame)

    # Generate and write standalone HTML
    html_content = generate_calibration_html(
        image_filename=image_path.name,
        output_json_filename=json_filename,
    )
    html_path.write_text(html_content, encoding="utf-8")

    return image_path, html_path
