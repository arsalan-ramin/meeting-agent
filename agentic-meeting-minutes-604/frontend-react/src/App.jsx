import { useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [requestedAttributes, setRequestedAttributes] = useState(
    "action items, notes, minutes, summary, date"
  );
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const canSubmit = useMemo(() => Boolean(file) && !loading, [file, loading]);

  const onSubmit = async (event) => {
    event.preventDefault();
    if (!file) {
      setError("Please select a transcript file.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("requested_attributes", requestedAttributes);

      const response = await fetch(`${API_BASE_URL}/analyze`, {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        const payload = await response.text();
        throw new Error(`Backend error (${response.status}): ${payload}`);
      }

      const payload = await response.json();
      setResult(payload);
    } catch (submitError) {
      setError(submitError.message || "Unknown error while calling backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="container">
      <section className="card">
        <h1>Meeting Transcript Extractor</h1>
        <p>
          Upload a transcript file, generate embeddings, and extract action items,
          notes, minutes, summary, date, and extra attributes.
        </p>

        <form className="form" onSubmit={onSubmit}>
          <label htmlFor="transcript">Transcript file</label>
          <input
            id="transcript"
            type="file"
            accept=".txt,.md,.log,.csv"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
            required
          />

          <label htmlFor="requested_attributes">Requested attributes (comma-separated)</label>
          <input
            id="requested_attributes"
            type="text"
            value={requestedAttributes}
            onChange={(event) => setRequestedAttributes(event.target.value)}
          />

          <button type="submit" disabled={!canSubmit}>
            {loading ? "Analyzing..." : "Analyze Transcript"}
          </button>
        </form>
      </section>

      {error ? (
        <section className="card error">
          <h2>Error</h2>
          <p>{error}</p>
        </section>
      ) : null}

      {result ? (
        <>
          <section className="card">
            <h2>Result</h2>
            <p><strong>Filename:</strong> {result.filename}</p>
            <p><strong>Requested:</strong> {result.requested_attributes?.join(", ")}</p>
          </section>

          <section className="card">
            <h2>Embeddings</h2>
            <p><strong>Model:</strong> {result.embeddings?.model_name}</p>
            <p><strong>Dimensions:</strong> {result.embeddings?.dimensions}</p>
            <p><strong>Chunk count:</strong> {result.embeddings?.chunk_count}</p>
            <p><strong>Preview vector:</strong> {JSON.stringify(result.embeddings?.preview_vector)}</p>
          </section>

          <section className="card">
            <h2>Extracted Attributes</h2>
            <h3>Summary</h3>
            <p>{result.extracted_attributes?.summary}</p>

            <h3>Date</h3>
            <p>{result.extracted_attributes?.date || "Not found"}</p>

            <h3>Action Items</h3>
            <ul>
              {(result.extracted_attributes?.action_items || []).map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>

            <h3>Notes</h3>
            <pre>{result.extracted_attributes?.notes}</pre>

            <h3>Minutes</h3>
            <pre>{result.extracted_attributes?.minutes}</pre>

            {result.extracted_attributes?.additional_attributes &&
            Object.keys(result.extracted_attributes.additional_attributes).length > 0 ? (
              <>
                <h3>Additional Attributes</h3>
                <ul>
                  {Object.entries(result.extracted_attributes.additional_attributes).map(([key, value]) => (
                    <li key={key}>
                      <strong>{key}:</strong> {value}
                    </li>
                  ))}
                </ul>
              </>
            ) : null}
          </section>

          <section className="card">
            <h2>Agent Evaluation</h2>
            <p><strong>Pass:</strong> {String(result.evaluation?.pass)}</p>
            <p><strong>Comment:</strong> {result.evaluation?.comment}</p>
            <p>
              <strong>Missing fields:</strong>{" "}
              {Array.isArray(result.evaluation?.missing_fields)
                ? result.evaluation.missing_fields.join(", ")
                : ""}
            </p>
          </section>
        </>
      ) : null}
    </main>
  );
}

export default App;
