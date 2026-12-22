import base64
import json
import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DroneVision AI", page_icon="🚁", layout="wide")

def setting(name, fallback=""):
    try:
        return st.secrets.get(name, os.getenv(name, fallback))
    except Exception:
        return os.getenv(name, fallback)

API_URL = setting("DRONE_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = setting("DRONE_API_KEY")
headers = {"X-API-Key": API_KEY} if API_KEY else {}

st.title("DroneVision AI")
st.caption("Aerial traffic detection · YOLO11n · CPU inference")
st.warning("Research prototype: small or crowded objects may be missed. Counts are estimates, not verified traffic statistics.")
with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU threshold", 0.10, 0.90, 0.70, 0.05)
    if st.button("Check API connection"):
        try:
            response = requests.get(f"{API_URL}/health", timeout=30)
            response.raise_for_status()
            st.success("API reachable; model file found.")
        except requests.RequestException:
            st.error("API unavailable. Check backend configuration.")

detect_tab, metrics_tab = st.tabs(["Detection workspace", "Model performance"])
with detect_tab:
    uploaded = st.file_uploader("Upload a drone image", type=["jpg","jpeg","png","webp"])
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        if len(image_bytes) > 8 * 1024**2:
            st.error("Upload an image of 8 MB or less.")
        else:
            import hashlib
            key = (hashlib.sha256(image_bytes).hexdigest(),confidence,iou)
            if st.button("Run detection", type="primary"):
                st.session_state.pop("prediction",None)
                with st.spinner("Running detection. A cold cloud API may take longer…"):
                    try:
                        response = requests.post(f"{API_URL}/predict",
                            files={"file":(uploaded.name,image_bytes,uploaded.type or "application/octet-stream")},
                            data={"confidence":confidence,"iou":iou},headers=headers,timeout=(15,150))
                        response.raise_for_status()
                        st.session_state["prediction"] = (key,response.json())
                    except requests.RequestException as exc:
                        message = "Detection failed. Check backend status and API key."
                        if exc.response is not None:
                            try: message = str(exc.response.json().get("detail",message))
                            except ValueError: pass
                        st.error(message)
            cached = st.session_state.get("prediction")
            if cached and cached[0] == key:
                result = cached[1]
                cols = st.columns(4)
                for col,label,value in zip(cols,["Objects","Vehicles","People","Inference time"],
                    [result["total_objects"],result["total_vehicles"],result["total_people"],f'{result["inference_ms"]:.0f} ms']):
                    col.metric(label,value)
                before,after = st.columns(2)
                before.image(image_bytes,caption="Original image",use_container_width=True)
                annotated = base64.b64decode(result["annotated_image_base64"])
                after.image(annotated,caption="Detected objects",use_container_width=True)
                chart,detail = st.columns([1,2])
                with chart:
                    st.subheader("Class distribution")
                    if result["class_counts"]:
                        counts = pd.DataFrame(list(result["class_counts"].items()),columns=["Class","Count"])
                        st.bar_chart(counts.set_index("Class"))
                    else: st.info("No detections at this threshold.")
                with detail:
                    st.subheader("Detection details")
                    table = pd.DataFrame(result["detections"],columns=["class_id","class_name","confidence","bbox"])
                    st.dataframe(table,use_container_width=True,hide_index=True)
                report = {k:v for k,v in result.items() if k!="annotated_image_base64"}
                a,b,c=st.columns(3)
                a.download_button("Annotated image",annotated,"prediction.jpg","image/jpeg")
                b.download_button("CSV detections",table.to_csv(index=False),"detections.csv","text/csv")
                c.download_button("JSON report",json.dumps(report,indent=2),"prediction.json","application/json")
            else:
                st.image(image_bytes,caption="Original image",width=650)
    else:
        st.info("Upload an aerial image to detect vehicles and people.")

with metrics_tab:
    try:
        from pathlib import Path
        m=json.loads((Path(__file__).parent/"results/metrics.json").read_text())
        st.subheader("Model evaluation")
        cols=st.columns(4)
        for col,(label,k) in zip(cols,[("Precision","precision"),("Recall","recall"),("mAP50","mAP50"),("mAP50–95","mAP50-95")]):
            col.metric(label,f'{100*m["validation"][k]:.2f}%')
        st.caption(f'Validation split · best epoch {m.get("best_epoch", "unknown")}')
        st.metric("Test mAP50 (rounded)",f'{100*m["test"]["mAP50"]:.1f}%')
        st.caption("Test PR curve; other final test metrics not supplied.")
        history=pd.read_csv(Path(__file__).parent/"results/training/results.csv")
        st.line_chart(history.set_index("epoch")[["metrics/mAP50(B)","metrics/mAP50-95(B)"]])
    except (OSError,ValueError,KeyError) as exc:
        st.info("Model evaluation files unavailable.")
