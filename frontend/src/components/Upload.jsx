export default function Upload({
  uploadItems,
  isLoading,
  onFileSelect,
  onRemoveFile,
  onClearFiles,
  onDetect
}) {
  const formatFileSize = (size) => {
    if (size < 1024 * 1024) {
      return `${(size / 1024).toFixed(1)} KB`;
    }

    return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  };

  const handleChange = (event) => {
    const files = Array.from(event.target.files ?? []);
    if (files.length) {
      onFileSelect(files);
    }
    event.target.value = "";
  };

  return (
    <section className="upload-card">
      <div className="card-heading">
        <span className="card-kicker">Step 1</span>
        <h2>Upload Tomato Leaf</h2>
      </div>

      <label className="upload-dropzone" htmlFor="leaf-upload">
        <input
          id="leaf-upload"
          type="file"
          multiple
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          onChange={handleChange}
          hidden
        />
        <span className="upload-icon">Leaf Scan</span>
        <strong>Choose one or many JPG / PNG images</strong>
        <p>Add a single tomato leaf or build a batch queue. You can remove any upload before analysis.</p>
      </label>

      <div className="preview-frame">
        {uploadItems.length ? (
          <div className="preview-grid">
            {uploadItems.map((item, index) => (
              <article className="preview-tile" key={item.id}>
                <img
                  src={item.previewUrl}
                  alt={`Tomato leaf preview ${index + 1}`}
                  className="preview-image"
                />
                <div className="preview-tile-body">
                  <strong>{item.file.name}</strong>
                  <small>{formatFileSize(item.file.size)}</small>
                </div>
                <button
                  type="button"
                  className="remove-button"
                  onClick={() => onRemoveFile(item.id)}
                  disabled={isLoading}
                >
                  Remove
                </button>
              </article>
            ))}
          </div>
        ) : (
          <div className="preview-placeholder">
            <span>No preview yet</span>
            <p>Your selected images will appear here before analysis starts.</p>
          </div>
        )}
      </div>

      <div className="upload-footer">
        <div>
          <span className="file-label">Upload queue</span>
          <p>
            {uploadItems.length
              ? `${uploadItems.length} image${uploadItems.length > 1 ? "s" : ""} selected`
              : "No image selected"}
          </p>
        </div>

        <div className="upload-action-group">
          <button
            type="button"
            className="secondary-button"
            onClick={onClearFiles}
            disabled={!uploadItems.length || isLoading}
          >
            Clear All
          </button>

          <button
            type="button"
            className="detect-button"
            onClick={onDetect}
            disabled={!uploadItems.length || isLoading}
          >
            {isLoading
              ? "Analyzing Leaves..."
              : uploadItems.length > 1
                ? `Detect ${uploadItems.length} Leaves`
                : "Detect Disease"}
          </button>
        </div>
      </div>
    </section>
  );
}
