import { useEffect, useState } from "react";

function formatConfidence(value) {
  if (typeof value !== "number") {
    return value;
  }

  const normalized = value <= 1 ? value * 100 : value;
  return `${normalized.toFixed(1)}%`;
}

function formatSource(source) {
  if (!source) {
    return "Unknown";
  }

  return source
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export default function Result({ results, uploadItems }) {
  const [selectedIndex, setSelectedIndex] = useState(0);

  useEffect(() => {
    setSelectedIndex((currentIndex) => Math.min(currentIndex, Math.max(results.length - 1, 0)));
  }, [results.length]);

  const result = results[selectedIndex];
  const selectedUpload = uploadItems[selectedIndex];

  if (!result) {
    return null;
  }

  const recommendationCards = [
    { title: "Precaution", value: result.precaution },
    { title: "Organic Remedy", value: result.organic_remedy },
    { title: "Chemical Remedy", value: result.chemical_remedy },
    { title: "Fertilizer Advice", value: result.fertilizer_advice }
  ];

  return (
    <section className="result-section">
      <div className="section-header">
        <div>
          <span className="card-kicker">Step 2</span>
          <h2>Disease Detection Report</h2>
        </div>
        <p>
          {results.length > 1
            ? `Batch report ready for ${results.length} uploaded leaves. Select any row to inspect the full result.`
            : "The segmented area highlights the infected regions used for severity estimation and remedy recommendation."}
        </p>
      </div>

      <div className="batch-summary-grid">
        <article className="metric-card primary">
          <span>Images Analyzed</span>
          <strong>{results.length}</strong>
          <small>Batch upload and single-image upload are both supported.</small>
        </article>
        <article className="metric-card">
          <span>Selected File</span>
          <strong>{selectedUpload?.file.name || result.uploaded_filename || `Leaf ${selectedIndex + 1}`}</strong>
          <small>Click another row below to switch the detailed report.</small>
        </article>
      </div>

      <div className="table-card">
        <div className="table-card-header">
          <h3>Batch Analysis Table</h3>
          <span>{results.length} result{results.length > 1 ? "s" : ""}</span>
        </div>

        <div className="result-table-shell">
          <table className="result-table">
            <thead>
              <tr>
                <th>#</th>
                <th>File</th>
                <th>Disease</th>
                <th>Confidence</th>
                <th>Severity %</th>
                <th>Level</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {results.map((item, index) => (
                <tr
                  key={`${item.uploaded_filename}-${index}`}
                  className={index === selectedIndex ? "active" : ""}
                >
                  <td>{index + 1}</td>
                  <td>{uploadItems[index]?.file.name || item.uploaded_filename}</td>
                  <td>{item.disease}</td>
                  <td>{formatConfidence(item.confidence)}</td>
                  <td>{item.severity_percentage}%</td>
                  <td>{item.severity_level}</td>
                  <td>
                    <button
                      type="button"
                      className="table-link-button"
                      onClick={() => setSelectedIndex(index)}
                    >
                      View
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="detail-heading">
        <span className="card-kicker">Selected Sample</span>
        <h3>{selectedUpload?.file.name || result.uploaded_filename || `Leaf ${selectedIndex + 1}`}</h3>
      </div>

      <div className="image-grid">
        <article className="image-card">
          <h3>Original Image</h3>
          <img
            src={selectedUpload?.previewUrl || result.original_image}
            alt="Original tomato leaf"
          />
        </article>
        <article className="image-card">
          <h3>Segmented Image</h3>
          <img src={result.segmented_image} alt="Segmented tomato leaf" />
        </article>
      </div>

      <div className="metric-grid">
        <article className="metric-card primary">
          <span>Disease Name</span>
          <strong>{result.disease}</strong>
          <small>
            Confidence: {formatConfidence(result.confidence)} | Source:{" "}
            {formatSource(result.prediction_source)}
          </small>
        </article>
        <article className="metric-card">
          <span>Severity Percentage</span>
          <strong>{result.severity_percentage}%</strong>
          <small>{result.disease_pixels} infected pixels detected</small>
        </article>
        <article className="metric-card">
          <span>Severity Level</span>
          <strong>{result.severity_level}</strong>
          <small>{result.total_pixels} total pixels analyzed</small>
        </article>
      </div>

      <div className="advice-grid">
        {recommendationCards.map((card) => (
          <article className="advice-card" key={card.title}>
            <h3>{card.title}</h3>
            <p>{card.value}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
