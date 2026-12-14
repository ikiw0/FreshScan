
import './HowToUse.css'

const steps = [
  {
    number: '01',
    title: 'Upload an Image',
    description:
      'Choose an image of a supported fruit or vegetable from your device. Make sure the item is clearly visible in the picture.'
  },
  {
    number: '02',
    title: 'Analyze Your Image',
    description:
      'Click the Start Analyze button and let FreshScan process your image using its AI-powered classification model.'
  },
  {
    number: '03',
    title: 'View Your Results',
    description:
      'Once the analysis is complete, FreshScan will display the product name, freshness status, and confidence score.'
  }
]

const supportedFoods = [
  'Apple',
  'Banana',
  'Bitter Gourd',
  'Cucumber',
  'Okra',
  'Orange',
  'Tomato'
]

function HowToUse() {
  return (
    <main className="how-to-use">
      <section className="guide-intro">
        <span className="guide-label">USER GUIDE</span>
        <h1>How to use FreshScan.</h1>
        <p>
          Checking the freshness of your fruits and vegetables
          is just a few simple steps away.
        </p>
      </section>

      <section className="guide-steps">
        {steps.map((step) => (
          <article className="guide-step" key={step.number}>
            <span className="step-number">{step.number}</span>

            <div className="step-content">
              <h2>{step.title}</h2>
              <p>{step.description}</p>
            </div>
          </article>
        ))}
      </section>

      <section className="supported-section">
        <span className="guide-label">SUPPORTED FOOD</span>

        <h2>What can FreshScan recognize?</h2>

        <p className="supported-description">
          FreshScan currently supports these seven types
          of fruits and vegetables.
        </p>

        <div className="food-list">
          {supportedFoods.map((food) => (
            <div className="food-item" key={food}>
              <span>{food}</span>
              <span className="food-status">Fresh / Rotten</span>
            </div>
          ))}
        </div>

        <p className="supported-note">
          Please upload an image of one of the supported items
          above. Images outside these categories may not be
          recognized correctly.
        </p>
      </section>

      <section className="guide-ending">
        <h2>Ready to give it a try?</h2>
        <p>
          Head back to the homepage and start checking your produce!
        </p>
      </section>
    </main>
  )
}

export default HowToUse
