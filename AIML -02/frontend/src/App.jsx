import React, { useEffect, useState } from "react";

const api = (path, opts = {}, user = "radiologist1") =>
  fetch("/api" + path, { ...opts, headers: { "X-User": user, ...(opts.headers || {}) } }).then(r => r.json());

export default function App() {
  const [tab, setTab] = useState("worklist");
  const [health, setHealth] = useState({});
  useEffect(() => { api("/health").then(setHealth).catch(() => {}); }, []);
  return (<>
    <div className="banner">FOR EDUCATION ONLY. NOT FOR CLINICAL USE.</div>
    {health.demo_mode && <div className="banner demo">UNTRAINED DEMO MODEL: predictions are meaningless</div>}
    <header>
      <b>MedImg-AI</b>
      <button className={tab === "worklist" ? "on" : ""} onClick={() => setTab("worklist")}>Worklist</button>
      <button className={tab === "audit" ? "on" : ""} onClick={() => setTab("audit")}>Audit log</button>
    </header>
    {tab === "worklist" ? <Worklist /> : <Audit />}
  </>);
}

function Worklist() {
  const [list, setList] = useState([]);
  const [sel, setSel] = useState(null);
  const [generating, setGenerating] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(false);

  const load = async () => {
    try {
      const data = await api("/studies");
      setList(data);
      if (!sel && data.length > 0) {
        setSel(data[0].study_id);
      }
    } catch (err) {
      console.error("Load studies error:", err);
    }
  };

  useEffect(() => {
    load();
    if (!autoRefresh) return;
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [autoRefresh]);

  const upload = async e => {
    const f = e.target.files[0];
    if (!f) return;
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", f);
      const res = await fetch("/api/upload", {
        method: "POST",
        body: fd,
        headers: { "X-User": "radiologist1" }
      });
      const data = await res.json();
      const updated = await api("/studies");
      setList(updated);
      if (data.study_id) {
        setSel(data.study_id);
      }
    } catch (err) {
      console.error("Upload error:", err);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const createDemoStudy = async () => {
    setGenerating(true);
    try {
      const res = await fetch("/api/demo/generate-study", { method: "POST" });
      const data = await res.json();
      const updated = await api("/studies");
      setList(updated);
      if (data.study_id) {
        setSel(data.study_id);
      }
    } catch (err) {
      console.error("Generate error:", err);
    } finally {
      setGenerating(false);
    }
  };

  const deleteStudy = async (sid) => {
    if (!window.confirm("Delete this study from the worklist?")) return;
    try {
      await fetch(`/api/studies/${sid}`, {
        method: "DELETE",
        headers: { "X-User": "radiologist1" }
      });
      setList(prev => prev.filter(item => item.study_id !== sid));
      if (sel === sid) {
        setSel(null);
      }
    } catch (err) {
      console.error("Delete error:", err);
    }
  };

  return (
    <div className="layout">
      <div className="panel" style={{ display: "flex", flexDirection: "column" }}>
        <div style={{ marginBottom: 10 }}>
          <label style={{ fontSize: 12, fontWeight: 600, display: "block", marginBottom: 4 }}>Upload DICOM file:</label>
          <input type="file" accept=".dcm,application/dicom" onChange={upload} disabled={uploading} style={{ marginBottom: 6 }} />
          {uploading && <div style={{ fontSize: 12, color: "#58a6ff", marginBottom: 6 }}>Processing scan & AI inference…</div>}
          <button className="act" style={{ background: "#238636", marginTop: 4, marginBottom: 8 }} disabled={generating || uploading} onClick={createDemoStudy}>
            {generating ? "Generating…" : "➕ New Demo Study"}
          </button>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderTop: "1px solid #30363d", paddingTop: 8, marginBottom: 6 }}>
          <b style={{ fontSize: 13 }}>Worklist ({list.length})</b>
          <button className="secondary-btn" onClick={load} title="Manual Refresh">🔄 Refresh</button>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8, fontSize: 11, color: "#8b949e" }}>
          <input type="checkbox" id="autorefresh" checked={autoRefresh} onChange={e => setAutoRefresh(e.target.checked)} />
          <label htmlFor="autorefresh">Auto-refresh (polling)</label>
        </div>

        <div style={{ flex: 1, overflowY: "auto" }}>
          {list.length === 0 && <div style={{ fontSize: 12, color: "#8b949e", textAlign: "center", marginTop: 20 }}>No studies uploaded yet.</div>}
          {list.map(s => (
            <div key={s.study_id} className={"item " + (sel === s.study_id ? "sel" : "")} onClick={() => setSel(s.study_id)}>
              <button
                className="del-btn"
                title="Delete study"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteStudy(s.study_id);
                }}
              >
                ✕
              </button>
              <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 2, paddingRight: 12 }}>{s.study_id.slice(0, 16)}…</div>
              {s.ai_uncertain && <span className="tag unc">AI uncertain</span>}
              {s.ood_warning && <span className="tag ood">OOD</span>}
              {s.status === "REJECTED_OOD" && <span className="tag rej">Not a CXR</span>}
              {s.decision && <span className="tag ok">{s.decision}</span>}
            </div>))}
        </div>
      </div>
      {sel ? <Viewer key={sel} id={sel} onDone={load} onDelete={deleteStudy} /> : <div className="panel" style={{ gridColumn: "2 / 4", display: "flex", alignItems: "center", justifyContent: "center" }}>Select or upload a study to begin review.</div>}
    </div>
  );
}

function Viewer({ id, onDone, onDelete }) {
  const [s, setS] = useState(null);
  const [alpha, setAlpha] = useState(0.7);
  const [comment, setComment] = useState("");
  const [msg, setMsg] = useState("");
  useEffect(() => { api("/studies/" + id).then(setS); }, [id]);
  if (!s) return <div className="panel" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>Loading scan and AI analysis…</div>;
  const r = s.result;
  const decide = async decision => {
    const res = await fetch(`/api/studies/${id}/decision`, { method: "POST",
      headers: { "Content-Type": "application/json", "X-User": "radiologist1" }, body: JSON.stringify({ decision, comment }) });
    const j = await res.json(); setMsg(res.ok ? `Saved. Audit hash ${j.hash.slice(0, 12)}…` : j.detail); onDone();
  };
  return (<>
    <div className="panel">
      {r.status !== "OK" ? (
        <div style={{ padding: 12 }}>
          <p style={{ color: "#ff7b72" }}>⚠ {r.reason || r.status}</p>
          <button className="act" onClick={async () => { await fetch(`/api/studies/${id}/reprocess`, { method: "POST" }); onDone(); }}>Retry AI Inference</button>
        </div>
      ) : (
        <>
          <div className="stage">
            <img src={`/api/studies/${id}/image`} alt="scan" />
            <img className="over" style={{ opacity: alpha }} src={`/api/studies/${id}/heatmap`} alt="Grad-CAM overlay" />
          </div>
          <div style={{ marginTop: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <span style={{ fontSize: 12 }}>Heatmap opacity:</span>
              <input type="range" min="0" max="1" step="0.05" value={alpha} onChange={e => setAlpha(+e.target.value)} style={{ flex: 1 }} />
              <span style={{ fontSize: 12, minWidth: 35 }}>{(alpha * 100).toFixed(0)}%</span>
            </div>
            <small style={{ color: "#8b949e" }}>Grad-CAM shows regions that influenced the model, not clinical reasoning.</small>
          </div>
        </>
      )}
    </div>

    <div className="panel">
      <h4>AI findings (calibrated)</h4>
      {r.probs && Object.entries(r.probs).map(([k, v]) => (
        <div key={k}>{k}: {(v * 100).toFixed(1)}% ± {(r.uncertainty[k] * 100).toFixed(1)}
          <div className="bar"><div style={{ width: v * 100 + "%" }} /></div></div>))}
      {r.ai_uncertain && <p style={{ color: "#f0b429" }}>⚠ AI is uncertain, so careful review is needed.</p>}
      {r.ood_warning && <p style={{ color: "#ff7b72" }}>⚠ Image looks unlike training data.</p>}
      <small>Model: {r.model_version}</small>
      <hr />
      {s.decision ? <p>Decision: <b>{s.decision}</b> by {s.decided_by}</p> : <>
        <textarea rows="3" placeholder="Comment (required to reject)" value={comment} onChange={e => setComment(e.target.value)} />
        <button className="act approve" onClick={() => decide("APPROVED")}>Approve</button>
        <button className="act reject" onClick={() => decide("REJECTED")}>Reject</button>
      </>}
      <p>{msg}</p>
      {onDelete && (
        <button className="act" style={{ background: "#21262d", color: "#f85149", border: "1px solid #30363d", marginTop: 12 }} onClick={() => onDelete(id)}>
          🗑 Delete Study
        </button>
      )}
    </div>
  </>);
}


function Audit() {
  const [rows, setRows] = useState([]); const [v, setV] = useState(null);
  useEffect(() => { api("/audit").then(setRows); }, []);
  return (<div className="panel" style={{ margin: 12 }}>
    <button onClick={() => api("/audit/verify").then(setV)}>Verify hash chain</button>
    {v && <b style={{ marginLeft: 12, color: v.valid ? "#3fb950" : "#ff7b72" }}>{v.valid ? "Chain intact ✓" : `TAMPERING detected at row ${v.broken_at_id}`}</b>}
    <table><thead><tr><th>#</th><th>Time</th><th>User</th><th>Study</th><th>Action</th><th>Detail</th><th>Model</th></tr></thead>
      <tbody>{rows.map(r => <tr key={r.id}><td>{r.id}</td><td>{new Date(r.ts * 1000).toLocaleString()}</td><td>{r.user}</td>
        <td>{r.study_id.slice(0, 10)}</td><td>{r.action}</td><td>{r.detail}</td><td>{r.model_version}</td></tr>)}</tbody></table>
  </div>);
}
