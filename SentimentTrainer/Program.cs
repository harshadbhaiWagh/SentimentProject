using System.Text;
using Microsoft.ML;
using Microsoft.ML.Data;

Console.OutputEncoding = Encoding.UTF8;

var mlContext = new MLContext(seed: 1);

Console.WriteLine("[1/5] Loading data...");
var dataView = mlContext.Data.LoadFromTextFile<SentimentData>(
    "sentiment_data.csv",
    hasHeader: true,
    separatorChar: ','
);

Console.WriteLine("[2/5] Shuffling data...");
var shuffled = mlContext.Data.ShuffleRows(dataView, seed: 1);

Console.WriteLine("[3/5] Building pipeline...");
var pipeline = mlContext.Transforms
    .CopyColumns(outputColumnName: "Label", inputColumnName: nameof(SentimentData.Sentiment))
    .Append(mlContext.Transforms.Text
        .FeaturizeText(
            outputColumnName: "Features",
            inputColumnName: nameof(SentimentData.SentimentText)
        )
    )
    .Append(mlContext.BinaryClassification.Trainers
        .SdcaLogisticRegression(
            labelColumnName: "Label",
            featureColumnName: "Features"
        )
    );

Console.WriteLine("[4/5] Training on full dataset...");
var model = pipeline.Fit(shuffled);

// Evaluate against the same data to confirm the model learned correctly
var trainPredictions = model.Transform(shuffled);
var metrics = mlContext.BinaryClassification
    .Evaluate(trainPredictions, labelColumnName: "Label");

Console.WriteLine("\n--- Model Evaluation (training data) ---");
Console.WriteLine($"  Accuracy : {metrics.Accuracy:P2}");
Console.WriteLine($"  AUC      : {metrics.AreaUnderRocCurve:P2}");
Console.WriteLine($"  F1 Score : {metrics.F1Score:P2}");
Console.WriteLine("  NOTE: Score is on training data.");
Console.WriteLine("  Real accuracy is best verified by");
Console.WriteLine("  testing the MVC app with new sentences.");
Console.WriteLine("----------------------------------------\n");

Console.WriteLine("[5/5] Saving model...");
mlContext.Model.Save(model, shuffled.Schema, "model.zip");
Console.WriteLine("  Saved -> model.zip\n");

// Quick predictions
var predictor = mlContext.Model
    .CreatePredictionEngine<SentimentData, SentimentPrediction>(model);

var samples = new[]
{
    new SentimentData { SentimentText = "I love this product!" },
    new SentimentData { SentimentText = "Terrible, broke after one day." },
    new SentimentData { SentimentText = "Great value for money." },
    new SentimentData { SentimentText = "Worst experience ever." },
    new SentimentData { SentimentText = "Absolutely fantastic quality!" },
    new SentimentData { SentimentText = "This is the worst thing I ever bought." },
    new SentimentData { SentimentText = "Really happy with this purchase." },
    new SentimentData { SentimentText = "Broken on arrival, very disappointed." }
};

Console.WriteLine("--- Quick Test Predictions ---");
foreach (var s in samples)
{
    var result = predictor.Predict(s);
    string label = result.PredictedLabel ? "[POSITIVE]" : "[NEGATIVE]";
    Console.WriteLine($"  \"{s.SentimentText}\"");
    Console.WriteLine($"  -> {label}  (Confidence: {result.Probability:P0})\n");
}

Console.WriteLine("Done! Press any key to exit.");
Console.ReadKey();

public class SentimentData
{
    [LoadColumn(0)]
    public string SentimentText { get; set; } = "";

    [LoadColumn(1)]
    public bool Sentiment { get; set; }
}

public class SentimentPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedLabel { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }
}