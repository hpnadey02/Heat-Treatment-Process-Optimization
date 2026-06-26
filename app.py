from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st

from agent_graph import ORCHESTRATOR
from bigquery_connector import BIGQUERY_CONNECTOR
from cloud_storage import CLOUD_STORAGE
from config import CONFIG
from credentials_manager import CREDENTIALS_MANAGER
from digital_twin import DIGITAL_TWIN, FurnaceInputs
from error_handler import HEALTH
from gcp_auth import GCP_AUTH
from hardness_model import HARDNESS_PREDICTOR
from ingestion import INGESTION
from microstructure_agent import MICROSTRUCTURE_AGENT
from optimizer_agent import SMART_AGENT, DecisionPackage
from parser import PARSER
from retriever import RETRIEVER
from synthetic_data import SYNTHETIC_DATA
from time_series_agent import TIME_SERIES_AGENT
from utils import redact
from vector_store import VECTOR_MANAGER


st.set_page_config(page_title="Smart Heat-Treatment Optimization Agent", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.55rem; }
    div[data-testid="stExpander"] { border-radius: 6px; }
    .status-ok { color: #147a50; font-weight: 650; }
    .status-warn { color: #8a5b00; font-weight: 650; }
    .status-bad { color: #9d2323; font-weight: 650; }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    st.title("Smart Heat-Treatment Optimization Agent")
    with st.sidebar:
        st.subheader("System")
        stats = VECTOR_MANAGER.stats()
        st.metric("Indexed Chunks", stats["chunks"])
        st.caption(f"Vector backend: {stats['backend']} | embeddings: {stats['embedding_model']}")
        status = GCP_AUTH.status()
        st.write("Google Cloud")
        st.markdown(_status_line("Service Account", status.service_account_loaded), unsafe_allow_html=True)
        st.markdown(_status_line("Vertex AI", status.vertex_ai_connected), unsafe_allow_html=True)
        st.markdown(_status_line("BigQuery", status.bigquery_connected), unsafe_allow_html=True)
        st.markdown(_status_line("Cloud Storage", status.cloud_storage_connected), unsafe_allow_html=True)
        if status.project_id:
            st.caption(f"Project: {status.project_id}")

    tabs = st.tabs(["Operations", "Knowledge", "Optimization", "Cloud", "Monitoring", "Data Lab"])
    with tabs[0]:
        operations_tab()
    with tabs[1]:
        knowledge_tab()
    with tabs[2]:
        optimization_tab()
    with tabs[3]:
        cloud_tab()
    with tabs[4]:
        monitoring_tab()
    with tabs[5]:
        data_lab_tab()


def operations_tab() -> None:
    st.subheader("Furnace Snapshot")
    inputs = furnace_inputs_form("ops")
    twin = DIGITAL_TWIN.simulate(inputs)
    hardness = HARDNESS_PREDICTOR.predict(inputs)

    cols = st.columns(4)
    cols[0].metric("Twin Hardness HRC", twin.predicted_hardness_hrc)
    cols[1].metric("ML Hardness HRC", hardness.hardness_hrc)
    cols[2].metric("Grain Size ASTM", twin.predicted_grain_size_astm)
    cols[3].metric("Residual Stress MPa", twin.predicted_residual_stress_mpa)

    st.line_chart(twin.furnace_curve, x="time_min", y="temperature_c", height=260)
    phase_cols = st.columns(4)
    for idx, (phase, value) in enumerate(twin.predicted_microstructure.items()):
        phase_cols[idx % 4].metric(phase, f"{value:.1f}%")
    if twin.warnings:
        st.warning("\n".join(twin.warnings))


def knowledge_tab() -> None:
    st.subheader("Knowledge Base")
    doc_count = len(list(CONFIG.documents_dir.glob("*"))) if CONFIG.documents_dir.exists() else 0
    cols = st.columns([1, 1, 2])
    include_asm = cols[0].checkbox("Index ASM folder", value=CONFIG.metallurgy_dir.exists())
    force = cols[1].checkbox("Force rebuild", value=False)
    if cols[2].button("Run Indexing", use_container_width=True):
        with st.spinner("Indexing sources"):
            result = INGESTION.index(include_asm=include_asm, force=force)
        st.success(f"Indexed {result['files_indexed']} files and {result['chunks_indexed']} chunks")
        st.json(result)

    uploaded = st.file_uploader("Upload SOPs, logs, or microscope images", accept_multiple_files=True)
    if uploaded:
        for item in uploaded:
            result = INGESTION.index_uploaded(item.name, item.getvalue())
            st.write(f"{item.name}: {result['chunks_indexed']} chunks")

    if doc_count == 0:
        st.info("No local files are present in the documents folder.")

    query = st.text_input("Retrieval query", value="AISI 4140 quench temper hardness energy optimization")
    material_filter = st.selectbox("Material filter", [""] + list(CONFIG.supported_materials))
    if st.button("Search Knowledge Base"):
        filters = {"material": material_filter} if material_filter else None
        results = RETRIEVER.query(query, metadata_filter=filters)
        show_retrieval_results(results)


def optimization_tab() -> None:
    st.subheader("Optimization")
    inputs = furnace_inputs_form("opt")
    target = st.number_input("Target hardness HRC", min_value=10.0, max_value=70.0, value=45.0, step=1.0)
    operator = st.text_input("Operator", value="operator")
    if st.button("Generate Advisory Schedule", type="primary"):
        with st.spinner("Running digital twin, retrieval, RL policy, and explanation"):
            package = ORCHESTRATOR.run(inputs, target_hardness=target, operator=operator)
        st.session_state["decision_package"] = package

    package = st.session_state.get("decision_package")
    if package:
        render_decision_package(package)


def cloud_tab() -> None:
    st.subheader("Google Cloud")
    uploaded = st.file_uploader("Upload credentials.json", type=["json"], key="credentials_upload")
    if uploaded:
        state = GCP_AUTH.refresh(uploaded.getvalue())
        if state.loaded:
            st.success(f"Loaded service account for project {state.project_id}")
        else:
            st.error(state.error)

    status = GCP_AUTH.status()
    cols = st.columns(5)
    cols[0].metric("Service Account", "Loaded" if status.service_account_loaded else "Missing")
    cols[1].metric("Project ID", status.project_id or "-")
    cols[2].metric("Vertex AI", "Connected" if status.vertex_ai_connected else "Offline")
    cols[3].metric("BigQuery", "Connected" if status.bigquery_connected else "Offline")
    cols[4].metric("Storage", "Connected" if status.cloud_storage_connected else "Offline")
    if status.errors:
        with st.expander("Cloud diagnostics"):
            for error in status.errors:
                st.write(error)

    st.divider()
    st.subheader("BigQuery")
    table = st.text_input("Table", value="")
    columns = st.text_input("Columns", value="")
    where = st.text_input("Where", value="")
    if st.button("Build SQL"):
        cols = [c.strip() for c in columns.split(",") if c.strip()]
        st.code(BIGQUERY_CONNECTOR.build_query(table, cols or None, where), language="sql")

    sql = st.text_area("SQL", value="", height=120)
    if st.button("Run BigQuery SQL") and sql.strip():
        try:
            result = BIGQUERY_CONNECTOR.execute(sql)
            st.dataframe(result.rows, use_container_width=True)
            st.json(result.schema)
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Cloud Storage")
    bucket = st.text_input("Bucket", value="")
    prefix = st.text_input("Prefix", value="")
    if st.button("List Objects") and bucket:
        try:
            st.dataframe([asdict(item) for item in CLOUD_STORAGE.list_objects(bucket, prefix)], use_container_width=True)
        except Exception as exc:
            st.error(str(exc))


def monitoring_tab() -> None:
    st.subheader("System Health")
    rows = HEALTH.dashboard_rows()
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No health events yet.")

    approval_path = CONFIG.logs_dir / "operator_approvals.json"
    if approval_path.exists():
        st.subheader("Human Approval Log")
        import json

        st.dataframe(json.loads(approval_path.read_text(encoding="utf-8")), use_container_width=True)


def data_lab_tab() -> None:
    st.subheader("Synthetic Data and Vision")
    n = st.slider("Synthetic cycles", min_value=25, max_value=1000, value=200, step=25)
    if st.button("Generate Synthetic Cycles"):
        rows = SYNTHETIC_DATA.generate_heat_treatment_cycles(n)
        st.session_state["synthetic_cycles"] = rows
        st.dataframe(rows, use_container_width=True)

    rows = st.session_state.get("synthetic_cycles", [])
    if rows:
        if st.button("Train Hardness Model"):
            result = HARDNESS_PREDICTOR.train_from_records(rows)
            st.success(f"Trained {result['model_name']} on {result['samples']} samples")
            st.json(result)
        target = st.selectbox("Forecast target", ["energy_kwh", "hardness_hrc", "temperature_c", "cooling_rate_c_min"])
        if st.button("Forecast Trend"):
            forecast = TIME_SERIES_AGENT.forecast(rows, target, horizon=24)
            st.line_chart(forecast.forecast, x="step", y="value")
            st.json(asdict(forecast))

    image = st.file_uploader("Microstructure image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="micro_image")
    if image:
        temp_path = CONFIG.runtime_dir / image.name
        temp_path.write_bytes(image.getvalue())
        result = MICROSTRUCTURE_AGENT.analyze(temp_path)
        st.image(str(temp_path), use_container_width=True)
        st.dataframe([{"phase": k, "pct": v} for k, v in result.phases.items()], use_container_width=True)
        st.write(result.asm_comparison)


def furnace_inputs_form(key_prefix: str) -> FurnaceInputs:
    with st.form(f"furnace_inputs_{key_prefix}"):
        cols = st.columns(4)
        material = cols[0].selectbox("Material", CONFIG.supported_materials, index=list(CONFIG.supported_materials).index("AISI 4140"))
        process = cols[1].selectbox("Process", CONFIG.supported_processes, index=list(CONFIG.supported_processes).index("Quenching"))
        atmosphere = cols[2].selectbox("Atmosphere", ["neutral", "endothermic", "vacuum", "nitrogen", "carburizing"])
        energy = cols[3].number_input("Energy kWh", min_value=1.0, max_value=10000.0, value=120.0, step=5.0, key=f"{key_prefix}_energy")

        cols = st.columns(4)
        temp = cols[0].number_input("Temperature C", min_value=500.0, max_value=1200.0, value=850.0, step=5.0, key=f"{key_prefix}_temp")
        soak = cols[1].number_input("Soak min", min_value=1.0, max_value=600.0, value=45.0, step=5.0, key=f"{key_prefix}_soak")
        heat = cols[2].number_input("Heating C/min", min_value=0.1, max_value=80.0, value=8.0, step=0.5, key=f"{key_prefix}_heat")
        cool = cols[3].number_input("Cooling C/min", min_value=0.1, max_value=250.0, value=45.0, step=1.0, key=f"{key_prefix}_cool")

        cols = st.columns(2)
        temper_temp = cols[0].number_input("Temper C", min_value=20.0, max_value=800.0, value=540.0, step=5.0, key=f"{key_prefix}_temper_temp")
        temper_time = cols[1].number_input("Temper min", min_value=0.0, max_value=600.0, value=60.0, step=5.0, key=f"{key_prefix}_temper_time")
        st.form_submit_button("Update")
    return FurnaceInputs(material, process, temp, soak, heat, cool, atmosphere, temper_temp, temper_time, energy)


def render_decision_package(package: DecisionPackage) -> None:
    optimized = package.optimized
    kpis = package.kpis
    cols = st.columns(6)
    cols[0].metric("Hardness HRC", package.optimized_twin["predicted_hardness_hrc"])
    cols[1].metric("Energy Savings", f"{kpis['energy_savings_pct']}%")
    cols[2].metric("Cycle Reduction", f"{kpis['cycle_time_reduction_pct']}%")
    cols[3].metric("CO2 Reduction", f"{kpis['co2_reduction_pct']}%")
    cols[4].metric("Cost Reduction", f"{kpis['cost_reduction_pct']}%")
    cols[5].metric("Utilization", f"{kpis['furnace_utilization_pct']}%")

    st.line_chart(package.optimized_twin["furnace_curve"], x="time_min", y="temperature_c", height=260)
    st.subheader("Optimized Schedule")
    st.json(optimized)

    st.subheader("Control Actions")
    st.dataframe(package.control_actions, use_container_width=True)

    st.subheader("Retrieved Sources")
    st.dataframe(package.retrieval_citations, use_container_width=True)

    st.subheader("Explanation")
    st.write(package.explanation["text"])

    st.subheader("Human Approval")
    approval_cols = st.columns(3)
    if approval_cols[0].button("Approve"):
        log = SMART_AGENT.record_human_decision(package, "approve", package.approval_gate["operator"])
        st.success(f"Approved at {log['timestamp']}")
    if approval_cols[1].button("Reject"):
        log = SMART_AGENT.record_human_decision(package, "reject", package.approval_gate["operator"])
        st.warning(f"Rejected at {log['timestamp']}")
    with approval_cols[2]:
        with st.popover("Modify"):
            new_cooling = st.number_input("Cooling C/min", value=float(optimized["cooling_rate_c_min"]))
            if st.button("Submit Modification"):
                log = SMART_AGENT.record_human_decision(package, "modify", package.approval_gate["operator"], {"cooling_rate_c_min": new_cooling})
                st.info(f"Modification logged at {log['timestamp']}")

    with st.expander("RL Learning Progress"):
        st.line_chart(package.rl["learning_progress"], x="step", y="reward")
        st.json(package.rl)


def show_retrieval_results(results: list[Any]) -> None:
    if not results:
        st.warning("No retrieval results. Index sources first or broaden the query.")
        return
    for result in results:
        md = result.metadata
        title = f"{md.get('document_name', 'source')} | page {md.get('page', '')} | score {result.score:.3f} | chunk {result.chunk_id}"
        with st.expander(title):
            st.write(result.text)
            st.json(redact(md))


def _status_line(label: str, ok: bool) -> str:
    cls = "status-ok" if ok else "status-warn"
    text = "Connected" if ok else "Not connected"
    return f"<span class='{cls}'>{label}: {text}</span>"


if __name__ == "__main__":
    main()

