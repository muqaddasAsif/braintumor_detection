import React, { useState } from "react";
import axios from "axios";

function Predict() {
    const [image, setImage] = useState(null);
    const [prediction, setPrediction] = useState(null);
    const [loading, setLoading] = useState(false);

    const handleImageChange = (e) => {
        setImage(e.target.files[0]);
        setPrediction(null); // Reset previous prediction
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        if (!image) return alert("Please select an image!");

        const formData = new FormData();
        formData.append("image", image);

        try {
            setLoading(true);
            const response = await axios.post(
                "http://127.0.0.1:5000/predict",
                formData,
                { headers: { "Content-Type": "multipart/form-data" } }
            );

            setPrediction(response.data);
        } catch (err) {
            console.error(err);
            alert("Error predicting tumor. Check console.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div style={{ textAlign: "center", marginTop: "50px" }}>
            <h2>Brain Tumor Detection</h2>
            <form onSubmit={handleSubmit}>
                <input type="file" accept="image/*" onChange={handleImageChange} />
                <br />
                <button type="submit" style={{ marginTop: "10px" }}>
                    {loading ? "Predicting..." : "Predict"}
                </button>
            </form>

            {image && (
                <div style={{ marginTop: "20px" }}>
                    <img src={URL.createObjectURL(image)} alt="Selected" width="300px" />
                </div>
            )}

            {prediction && (
                <div style={{ marginTop: "20px" }}>
                    <h3>Prediction:</h3>
                    <p>Tumor Name: {prediction.tumor_name}</p>
                    <p>Tumor Size: {prediction.tumor_size_cm} cm</p>
                    <p>Confidence: {prediction.confidence.toFixed(2)}%</p>
                </div>
            )}
        </div>
    );
}

export default Predict;


export default Predict;

