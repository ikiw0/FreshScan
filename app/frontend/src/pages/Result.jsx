
import { useLocation, useNavigate } from 'react-router-dom'
import { useEffect, useState } from 'react'

function Result() {
  const location = useLocation()
  const navigate = useNavigate()

  const file = location.state?.file

  const [previewUrl, setPreviewUrl] = useState(null)
  const [scanStatus, setScanStatus] = useState('ready')
  const [prediction, setPrediction] = useState(null)
  const [errorMessage, setErrorMessage] = useState('')

  // Create image preview
  useEffect(() => {
    if (!file) return

    const imageUrl = URL.createObjectURL(file)
    setPreviewUrl(imageUrl)

    return () => {
      URL.revokeObjectURL(imageUrl)
    }
  }, [file])

  // Send image to FastAPI
  async function handleAnalyze() {
    setScanStatus('analyzing')
    setErrorMessage('')
    setPrediction(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(
        'http://127.0.0.1:8000/predict',
        {
          method: 'POST',
          body: formData
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Failed to analyze the image.'
        )
      }

      // Check whether the image is valid
      if (!data.valid) {
        setScanStatus('invalid')
        return
      }

      // Convert backend response into frontend data
      setPrediction({
        productName: data.product_name,
        freshness: data.freshness,
        confidence: data.confidence,
        message: data.prediction
      })

      setScanStatus('complete')

    } catch (error) {
      console.error('Analysis error:', error)

      setErrorMessage(
        error.message || 'Unable to connect to FreshScan API.'
      )

      setScanStatus('error')
    }
  }

  if (!file) {
    return (
      <main className="result-page">
        <h1>No Image Selected</h1>
        <p>Please upload an image before analyzing.</p>

        <button
          className="analyze-button"
          onClick={() => navigate('/')}
        >
          Back to Home
        </button>
      </main>
    )
  }

  return (
    <main className="result-page">
      <h1>Scan Results</h1>

      <p>
        {scanStatus === 'ready'
          ? 'Review your image before starting the analysis.'
          : scanStatus === 'analyzing'
          ? 'Your food freshness analysis is in progress.'
          : scanStatus === 'complete'
          ? 'Your food freshness analysis is complete.'
          : scanStatus === 'invalid'
          ? 'The uploaded image could not be recognized.'
          : 'Something went wrong during the analysis.'}
      </p>

      {previewUrl && (
        <img
          src={previewUrl}
          alt="Uploaded food"
          className="result-image"
        />
      )}

      <div className="analyzing-card">

        {/* READY STATE */}
        {scanStatus === 'ready' && (
          <>
            <h2>Ready to analyze your image?</h2>

            <p>
              Start the analysis to check your food's freshness.
            </p>

            <button
              className="analyze-button"
              onClick={handleAnalyze}
            >
              Start Analyze
            </button>
          </>
        )}

        {/* ANALYZING STATE */}
        {scanStatus === 'analyzing' && (
          <>
            <div className="loader"></div>

            <h2>Analyzing your food...</h2>

            <p>
              Please wait while FreshScan processes your image.
            </p>
          </>
        )}

        {/* COMPLETE STATE */}
        {scanStatus === 'complete' && prediction && (
          <div className="scan-result">

            <div className="result-heading">
              <h2>Analysis Complete</h2>

              <span
                className={`status-badge ${
                  prediction.freshness.toLowerCase()
                }`}
              >
                {prediction.freshness}
              </span>
            </div>

            <div className="result-detail">
              <span>Product Name</span>
              <strong>{prediction.productName}</strong>
            </div>

            <div className="result-detail">
              <span>Freshness Status</span>

              <strong
                className={`freshness-text ${
                  prediction.freshness.toLowerCase()
                }`}
              >
                {prediction.freshness}
              </strong>
            </div>

            <div className="result-detail">
              <span>Confidence Score</span>
              <strong>{prediction.confidence}%</strong>
            </div>

            <div className="confidence-bar">
              <div
                className="confidence-progress"
                style={{
                  width: `${prediction.confidence}%`
                }}
              ></div>
            </div>

            <div className="prediction-summary">
              <h3>Prediction Result</h3>
              <p>{prediction.message}</p>
            </div>

            <button
              className="analyze-button"
              onClick={() => navigate('/')}
            >
              Scan Another Image
            </button>

          </div>
        )}

        {/* INVALID IMAGE STATE */}
        {scanStatus === 'invalid' && (
          <div className="scan-error">
            <h2>Invalid Image</h2>

            <p>
              This image is not recognized as a supported fruit
              or vegetable. Please upload an image of a supported
              fruit or vegetable.
            </p>

            <button
              className="analyze-button"
              onClick={() => navigate('/')}
            >
              Try Again
            </button>
          </div>
        )}

        {/* ERROR STATE */}
        {scanStatus === 'error' && (
          <div className="scan-error">
            <h2>Analysis Failed</h2>

            <p>{errorMessage}</p>

            <button
              className="analyze-button"
              onClick={handleAnalyze}
            >
              Try Again
            </button>
          </div>
        )}

      </div>
    </main>
  )
}

export default Result
