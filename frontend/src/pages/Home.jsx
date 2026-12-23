import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import Result from "../components/Result";
import Upload from "../components/Upload";

const ACCEPTED_TYPES = ["image/jpeg", "image/png"];

const pipelineSteps = [
  {
    title: "RT-DETR Detection",
    description: "Finds the tomato leaf and extracts the region of interest before analysis."
  },
  {
    title: "Mask2Former Segmentation",
    description: "Segments suspicious regions so the infected tissue can be measured precisely."
  },
  {
    title: "Severity Analytics",
    description: "Counts white mask pixels against total pixels to estimate disease severity."
  },
  {
    title: "Smart Remedy Guidance",
    description: "Maps the disease class to practical precautions, remedies, and fertilizer advice."
  }
];

const teamMembers = [
  { name: "Ch. Mohansai Kumar", role: "Supervisor" },
  { name: "N. Mouniswar Reddy", role: "Student" },
  { name: "C. Lokesh", role: "Student" },
  { name: "Y. Sahil", role: "Student" }
];

export default function Home() {
  const [uploadItems, setUploadItems] = useState([]);
  const [results, setResults] = useState([]);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const uploadItemsRef = useRef([]);

  useEffect(() => {
    uploadItemsRef.current = uploadItems;
  }, [uploadItems]);

  useEffect(() => {
    return () => {
      uploadItemsRef.current.forEach((item) => {
        if (item.previewUrl.startsWith("blob:")) {
          URL.revokeObjectURL(item.previewUrl);
        }
      });
    };
  }, []);

  const revokePreviewUrl = (previewUrl) => {
    if (previewUrl?.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
  };

  const createFileId = (file) => `${file.name}-${file.size}-${file.lastModified}`;

  const handleFileSelect = (files) => {
    if (!files?.length) {
      return;
    }

    const validFiles = [];
    let skippedInvalid = 0;

    files.forEach((file) => {
      if (!ACCEPTED_TYPES.includes(file.type)) {
        skippedInvalid += 1;
        return;
      }

      validFiles.push(file);
    });

    if (!validFiles.length) {
      setError("Please upload JPG or PNG images only.");
      return;
    }

    setUploadItems((currentItems) => {
      const existingIds = new Set(currentItems.map((item) => item.id));
      const newItems = validFiles
        .filter((file) => !existingIds.has(createFileId(file)))
        .map((file) => ({
          id: createFileId(file),
          file,
          previewUrl: URL.createObjectURL(file)
        }));

      if (!newItems.length) {
        setError("Those images are already in the upload queue.");
        return currentItems;
      }

      return [...currentItems, ...newItems];
    });

    setResults([]);
    setError(
      skippedInvalid
        ? `${skippedInvalid} file${skippedInvalid > 1 ? "s were" : " was"} skipped. Only JPG and PNG are supported.`
        : ""
    );
  };

  const handleRemoveFile = (fileId) => {
    setUploadItems((currentItems) => {
      const removedItem = currentItems.find((item) => item.id === fileId);
      if (removedItem) {
        revokePreviewUrl(removedItem.previewUrl);
      }

      return currentItems.filter((item) => item.id !== fileId);
    });
    setResults([]);
    setError("");
  };

  const handleClearFiles = () => {
    uploadItemsRef.current.forEach((item) => revokePreviewUrl(item.previewUrl));
    setUploadItems([]);
    setResults([]);
    setError("");
  };

  const handleDetect = async () => {
    if (!uploadItems.length) {
      setError("Select at least one tomato leaf image first.");
      return;
    }

    const formData = new FormData();
    uploadItems.forEach((item) => {
      formData.append("images", item.file, item.file.name);
    });

    setIsLoading(true);
    setError("");

    try {
      const response = await api.post("/detect-batch", formData, {
        headers: {
          "Content-Type": "multipart/form-data"
        }
      });
      setResults(response.data.results || []);
    } catch (requestError) {
      const detail = requestError.response?.data?.detail;
      setError(
        typeof detail === "string"
          ? detail
          : "Detection failed. Please try another image."
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="page-shell">
      <section className="hero-panel">
        <div className="hero-copy">
          <span className="eyebrow">AI Tomato Leaf Diagnostics</span>
          <h1>Leaf Disease Detection</h1>
          <p className="hero-text">
            Upload a tomato leaf image to detect the leaf, segment the diseased region, calculate
            infection percentage, identify the disease, and receive practical treatment guidance.
          </p>

          <div className="pill-row">
            <span className="pill">FastAPI Backend</span>
            <span className="pill">React + Vite Frontend</span>
            <span className="pill">RT-DETR Ready</span>
            <span className="pill">Mask2Former Ready</span>
          </div>

          <div className="workflow-grid">
            {pipelineSteps.map((step) => (
              <article className="workflow-card" key={step.title}>
                <h3>{step.title}</h3>
                <p>{step.description}</p>
              </article>
            ))}
          </div>
        </div>

        <Upload
          uploadItems={uploadItems}
          isLoading={isLoading}
          onFileSelect={handleFileSelect}
          onRemoveFile={handleRemoveFile}
          onClearFiles={handleClearFiles}
          onDetect={handleDetect}
        />
      </section>

      {error ? <div className="status-banner error">{error}</div> : null}

      {results.length ? (
        <Result results={results} uploadItems={uploadItems} />
      ) : (
        <section className="empty-state">
          <div>
            <span className="empty-label">Awaiting Analysis</span>
            <h2>Upload one tomato leaf or a batch of leaves to generate the disease report.</h2>
            <p>
              The app will return a batch report table, segmented images, confidence, severity
              percentage, severity level, and the recommended agricultural actions.
            </p>
          </div>
        </section>
      )}

      <footer className="project-footer">
        <div className="footer-header">
          <span className="footer-kicker">Major Project</span>
          <h2>Developed By</h2>
        </div>

        <div className="footer-grid">
          <section className="footer-card">
            <span className="footer-label">University</span>
            <p className="footer-university">
              Vel Tech Rangarajan Dr. Sagunthala R&amp;D Institute of Science and Technology
            </p>
          </section>

          <section className="footer-card">
            <span className="footer-label">Team Members</span>
            <div className="footer-members">
              {teamMembers.map((member) => (
                <div className="footer-member" key={member.name}>
                  <strong>{member.name}</strong>
                  <span>{member.role}</span>
                </div>
              ))}
            </div>
          </section>
        </div>
      </footer>
    </main>
  );
}
