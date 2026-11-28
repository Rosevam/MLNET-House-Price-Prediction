using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

// Locate the Corrected_Data folder
string dataFolder = Path.GetFullPath(
    Path.Combine(
        AppDomain.CurrentDomain.BaseDirectory,
        "..", "..", "..",
        "Data",
        "Corrected_Data"
    )
);

// Define final dataset paths
string trainingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Training_Final.csv"
);

string testingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Testing_Final.csv"
);

// Check dataset files
if (!File.Exists(trainingPath) || !File.Exists(testingPath))
{
    Console.WriteLine("Training or testing dataset not found!");
    return;
}

// Create ML.NET environment
MLContext mlContext = new MLContext(seed: 42);

// Load training data
IDataView trainingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        trainingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Load testing data
IDataView testingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        testingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Define categorical preprocessing
var categoricalPipeline =
    mlContext.Transforms.Categorical.OneHotEncoding(
        "SuburbEncoded",
        nameof(HouseData.Suburb)
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "TypeEncoded",
            nameof(HouseData.Type)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "MethodEncoded",
            nameof(HouseData.Method)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "SellerGEncoded",
            nameof(HouseData.SellerG)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "CouncilAreaEncoded",
            nameof(HouseData.CouncilArea)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "RegionnameEncoded",
            nameof(HouseData.Regionname)
        )
    );

// Combine numerical and categorical features
var featurePipeline =
    mlContext.Transforms.Concatenate(
        "Features",
        nameof(HouseData.Rooms),
        nameof(HouseData.Distance),
        nameof(HouseData.Postcode),
        nameof(HouseData.Bedroom2),
        nameof(HouseData.Bathroom),
        nameof(HouseData.Car),
        nameof(HouseData.Landsize),
        nameof(HouseData.BuildingArea),
        nameof(HouseData.YearBuilt),
        nameof(HouseData.Lattitude),
        nameof(HouseData.Longtitude),
        nameof(HouseData.Propertycount),
        "SuburbEncoded",
        "TypeEncoded",
        "MethodEncoded",
        "SellerGEncoded",
        "CouncilAreaEncoded",
        "RegionnameEncoded"
    )
    .Append(
        mlContext.Transforms.NormalizeMeanVariance(
            "Features"
        )
    );

// Define target variable and preprocessing pipeline
var preprocessingPipeline =
    mlContext.Transforms.CopyColumns(
        "Label",
        nameof(HouseData.Price)
    )
    .Append(categoricalPipeline)
    .Append(featurePipeline);

// Define SDCA regression trainer
var trainingPipeline =
    preprocessingPipeline.Append(
        mlContext.Regression.Trainers.Sdca(
            labelColumnName: "Label",
            featureColumnName: "Features"
        )
    );

// Train the model using training data
Console.WriteLine("TRAINING SDCA REGRESSION MODEL");
Console.WriteLine("==============================");

var trainedModel = trainingPipeline.Fit(trainingData);

Console.WriteLine("Model training completed successfully!");

// Generate predictions using testing data
IDataView predictions =
    trainedModel.Transform(testingData);

// Display actual and predicted prices
var predictionResults = mlContext.Data
    .CreateEnumerable<PricePrediction>(
        predictions,
        reuseRowObject: false
    )
    .Take(10);

Console.WriteLine("\nFIRST 10 PRICE PREDICTIONS");
Console.WriteLine("==========================");

foreach (var result in predictionResults)
{
    Console.WriteLine(
        $"Actual Price: {result.ActualPrice:N0} AUD | " +
        $"Predicted Price: {result.PredictedPrice:N0} AUD"
    );
}

Console.WriteLine(
    "\nSDCA model predictions generated successfully!"
);

// Dataset structure matching the final CSV
public class HouseData
{
    [LoadColumn(0)]
    public string Suburb { get; set; } = "";

    // Column 1: Address (excluded)

    [LoadColumn(2)]
    public float Rooms { get; set; }

    [LoadColumn(3)]
    public string Type { get; set; } = "";

    [LoadColumn(4)]
    public float Price { get; set; }

    [LoadColumn(5)]
    public string Method { get; set; } = "";

    [LoadColumn(6)]
    public string SellerG { get; set; } = "";

    // Column 7: Date (excluded)

    [LoadColumn(8)]
    public float Distance { get; set; }

    [LoadColumn(9)]
    public float Postcode { get; set; }

    [LoadColumn(10)]
    public float Bedroom2 { get; set; }

    [LoadColumn(11)]
    public float Bathroom { get; set; }

    [LoadColumn(12)]
    public float Car { get; set; }

    [LoadColumn(13)]
    public float Landsize { get; set; }

    [LoadColumn(14)]
    public float BuildingArea { get; set; }

    [LoadColumn(15)]
    public float YearBuilt { get; set; }

    [LoadColumn(16)]
    public string CouncilArea { get; set; } = "";

    [LoadColumn(17)]
    public float Lattitude { get; set; }

    [LoadColumn(18)]
    public float Longtitude { get; set; }

    [LoadColumn(19)]
    public string Regionname { get; set; } = "";

    [LoadColumn(20)]
    public float Propertycount { get; set; }
}

// Prediction output structure
public class PricePrediction
{
    [ColumnName("Label")]
    public float ActualPrice { get; set; }

    [ColumnName("Score")]
    public float PredictedPrice { get; set; }
}