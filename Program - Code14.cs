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

// Check whether both files exist
if (!File.Exists(trainingPath) || !File.Exists(testingPath))
{
    Console.WriteLine("Training or testing dataset not found!");
    return;
}

// Create ML.NET environment
MLContext mlContext = new MLContext(seed: 42);

// Load training dataset
IDataView trainingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        trainingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Load testing dataset
IDataView testingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        testingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Define preprocessing pipeline
var preprocessingPipeline =
    mlContext.Transforms.CopyColumns(
        "Label",
        nameof(HouseData.Price)
    )

    // One-hot encode categorical features
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "SuburbEncoded",
            nameof(HouseData.Suburb)
        )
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
    )

    // Combine numerical and encoded categorical features
    .Append(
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
    )

    // Normalize the combined feature vector
    .Append(
        mlContext.Transforms.NormalizeMeanVariance(
            "Features"
        )
    );

// Fit preprocessing using training data only
ITransformer preprocessingModel =
    preprocessingPipeline.Fit(trainingData);

// Transform training and testing datasets
IDataView transformedTrainingData =
    preprocessingModel.Transform(trainingData);

IDataView transformedTestingData =
    preprocessingModel.Transform(testingData);

// Display preprocessing results
Console.WriteLine("ML.NET PREPROCESSING");
Console.WriteLine("===================");

Console.WriteLine(
    $"Training records: {mlContext.Data.CreateEnumerable<HouseData>(transformedTrainingData, false).Count()}"
);

Console.WriteLine(
    $"Testing records: {mlContext.Data.CreateEnumerable<HouseData>(transformedTestingData, false).Count()}"
);

// Display feature vector information
var featureType =
    (VectorDataViewType)transformedTrainingData.Schema["Features"].Type;

Console.WriteLine(
    $"Feature vector size: {featureType.Size}"
);

Console.WriteLine(
    $"Target column: Label (Price)"
);

// Check the first transformed training record
var firstRecord = mlContext.Data
    .CreateEnumerable<ModelInput>(
        transformedTrainingData,
        reuseRowObject: false
    )
    .First();

Console.WriteLine("\nFirst transformed training record:");
Console.WriteLine($"Label (Price): {firstRecord.Label}");
Console.WriteLine($"Feature vector length: {firstRecord.Features.Length}");

Console.WriteLine("\nPreprocessing completed successfully!");

// Define the original dataset structure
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

// Define the transformed model input
public class ModelInput
{
    [ColumnName("Label")]
    public float Label { get; set; }

    [ColumnName("Features")]
    public float[] Features { get; set; } = Array.Empty<float>();
}