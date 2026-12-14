
import './About.css'

function About() {
  const teamMembers = [
    'Ahmad Rizki Wardana',
    'Pandya Zannito Prawoko',
    'Alif Agil',
    'Justine Carneggie',
    'Fahrurrazi Athariq'
  ]

  return (
    <main className="about-page">

      {/* HERO / ABOUT FRESHSCAN */}
      <section className="about-hero">
        <span className="section-label">GET TO KNOW US</span>

        <h1>
          About <span>FreshScan.</span>
        </h1>

        <p>
          FreshScan is an AI-powered application designed to help
          people identify the freshness of fruits and vegetables
          through image classification. We created FreshScan to
          make freshness checking easier and more accessible, as
          identifying whether produce is fresh or rotten can
          sometimes be challenging. With the help of Deep Learning,
          we aim to turn this simple everyday task into a smarter
          and more convenient experience!
        </p>
      </section>

      {/* OUR PURPOSE */}
      <section className="about-section">
        <span className="section-label">01 — OUR PURPOSE</span>

        <h2>Making everyday choices easier.</h2>

        <p>
          Our goal is to make food freshness identification more
          practical through accessible AI technology. We believe
          technology should simplify everyday activities and help
          people make more informed decisions. Through FreshScan,
          we hope to bring a little more confidence and convenience
          to your daily food choices!
        </p>
      </section>

      {/* OUR METHOD */}
      <section className="about-section">
        <span className="section-label">02 — OUR METHOD</span>

        <h2>Powered by intelligent technology.</h2>

        <p>
          FreshScan uses <strong>MobileNetV2</strong>, a pre-trained
          Deep Learning model, adapted through transfer learning
          for fruit and vegetable freshness classification.
        </p>

        <p>
          Our model is trained and evaluated using a public dataset
          containing <strong>18 classes</strong>: nine types of
          fruits and vegetables, each categorized as fresh or
          rotten. The images undergo resizing and ImageNet
          normalization before being processed by the model.
        </p>

        <p>
          Built with <strong>PyTorch</strong>, FreshScan combines
          image classification with a web application developed
          using <strong>React.js</strong> and <strong>FastAPI</strong>,
          bringing AI-powered freshness detection right to your
          browser.
        </p>
      </section>

      {/* MEET OUR TEAM */}
      <section className="about-section team-section">
        <span className="section-label">03 — MEET OUR TEAM</span>

        <h2>The people behind FreshScan.</h2>

        <p>
          And that's the story behind FreshScan! This project is
          made possible by a team of passionate students who share
          an interest in technology and innovation. We hope
          FreshScan brings something useful to your everyday life.
          Thank you for being part of our journey!
        </p>

        <div className="team-list">
          <h3>The FreshScan Team</h3>

          {teamMembers.map((member, index) => (
            <div className="team-member" key={member}>
              <span className="team-number">
                {String(index + 1).padStart(2, '0')}
              </span>

              <span className="team-name">{member}</span>
            </div>
          ))}
        </div>
      </section>

      {/* FOOTER */}
      <footer className="about-footer">
        <span>FreshScan.</span>
        <p>Making freshness identification smarter.</p>
      </footer>

    </main>
  )
}

export default About
