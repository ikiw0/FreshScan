
import {
  BrowserRouter,
  Routes,
  Route,
  useNavigate
} from 'react-router-dom'

import Navbar from './components/Navbar'
import About from './pages/About'
import Result from './pages/Result'
import './App.css'
import HowToUse from './pages/HowToUse'

function Home() {
  const navigate = useNavigate()

  function handleFileChange(event) {
    const file = event.target.files[0]

    if (file) {
      navigate('/result', {
        state: { file: file }
      })
    }
  }

  return (
    <>
      <main className="main-content">
        <section className="hero">
          <h1>
            Know Your Food.
            <br />
            <span className="highlight">
              Know Its Freshness.
            </span>
          </h1>

          <p className="hero-description">
            Curious about your food's <strong>freshness</strong>?
            <br />
            Let <strong>FreshScan</strong> take a look.
          </p>

          <label className="upload-button">
            <span className="upload-button-text">
              Upload Food Image
            </span>

            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={handleFileChange}
              hidden
            />
          </label>

          <p className="upload-info">
            JPG &nbsp;·&nbsp; PNG &nbsp;·&nbsp; WEBP
            &nbsp;·&nbsp; Max 10 MB
          </p>
        </section>
      </main>

      <footer className="footer">
        FreshScan · AI-Powered Food Freshness Classification
      </footer>
    </>
  )
}

function App() {
  return (
    <BrowserRouter>
      <div className="app">
        <Navbar />

        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/about" element={<About />} />
          <Route path="/result" element={<Result />} />
          <Route path="/how-to-use" element={<HowToUse />} />
        </Routes>
      </div>
    </BrowserRouter>
  )
}

export default App
