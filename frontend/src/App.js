import React, { useState } from "react";
import "./App.css";

function App() {
    const [files, setFiles] = useState([]);
    const [results, setResults] = useState([]);

    const handleChange = (e) => {
        setFiles(Array.from(e.target.files));
        setResults([]);
    };

    const predict = async () => {
        if (files.length === 0) {
            alert("Please select at least one image!");
            return;
        }

        const formData = new FormData();
        files.forEach(file => {
            formData.append("images", file); // must match backend
        });

        try {
            const response = await fetch("http://127.0.0.1:5000/predict", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw new Error("Prediction failed");
            }

            const data = await response.json();
            console.log("Backend Response:", data);

            // Combine file previews with predictions
            const combinedResults = data.map((item, idx) => ({
                image: URL.createObjectURL(files[idx]),
                tumor_name: item.tumor_name,
                tumor_size_cm: item.tumor_size_cm,
                confidence: item.confidence,
               //\backendask_image: item.mask_image
            }));

            setResults(combinedResults);

        } catch (err) {
            console.error("Prediction error:", err);
            alert("Error getting predictions");
        }
    };

    return (
        <div className="container">
            <h1>Brain Tumor Detection</h1>

            <input type="file" multiple onChange={handleChange} />
            <button onClick={predict}>Predict</button>

            <div className="row">
                {results.map((res, idx) => (
                    <div className="column" key={idx}>
                        <img src={res.image} alt={`Scan ${idx + 1}`} />

                        {/* Mask overlay */}
                        {res.mask_image && (
                            <img
                                src={`data:image/jpeg;base64,${res.mask_image}`}
                                alt="Mask Overlay"
                            />
                        )}

                        <p><strong>Tumor:</strong> {res.tumor_name}</p>
                        <p><strong>Size:</strong> {res.tumor_size_cm} cm</p>
                        <p><strong>Confidence:</strong> {res.confidence}%</p>
                    </div>
                ))}
            </div>
        </div>
    );
}

export default App;
