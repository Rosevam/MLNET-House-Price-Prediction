// House Price Prediction with Input Validation

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.VisualBasic.FileIO;

namespace HousePricePrediction
{
    internal class Program
    {
        static void Main(string[] args)
        {
            MLContext mlContext = new MLContext(seed: 42);

            // Locate the project data folder
            string dataFolder = Path.GetFullPath(
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "..", "..", "..",
                    "Data",
                    "Corrected_Data"
                )
            );

            string modelPath = Path.Combine(
                dataFolder,
                "LightGBM_FinalModel.zip"
            );

            string trainingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Training_Final.csv"
            );

            // Check whether the required files exist
            if (!File.Exists(modelPath))
            {
                Console.WriteLine("Error: The trained model was not found.");
                Console.WriteLine(modelPath);
                return;
            }

            if (!File.Exists(trainingPath))
            {
                Console.WriteLine("Error: The training dataset was not found.");
                Console.WriteLine(trainingPath);
                return;
            }

            // Load valid categorical values from the training dataset
            Console.WriteLine("Loading valid input categories...");

            CategoryOptions categories =
                LoadCategoriesFromTrainingData(trainingPath);

            Console.WriteLine("Categories loaded successfully.");
            Console.WriteLine();

            // Load the trained LightGBM model
            ITransformer trainedModel =
                mlContext.Model.Load(modelPath, out DataViewSchema modelSchema);

            PredictionEngine<HouseData, PredictionOutput> predictionEngine =
                mlContext.Model.CreatePredictionEngine<HouseData, PredictionOutput>(
                    trainedModel
                );

            Console.WriteLine("================================================");
            Console.WriteLine("       HOUSE PRICE PREDICTION SYSTEM");
            Console.WriteLine("================================================");
            Console.WriteLine();

            Console.WriteLine("Enter the characteristics of the house.");
            Console.WriteLine("For decimal numbers, use a dot (.).");
            Console.WriteLine();

            HouseData house = new HouseData();

            // Property information
            Console.WriteLine("PROPERTY INFORMATION");
            Console.WriteLine("-------------------");

            // Categorical inputs with validation
            house.Suburb =
                ReadCategory("Suburb", categories.Suburbs);

            house.Rooms =
                ReadFloat("Number of rooms");

            house.Type =
                ReadCategory("Property type (h, u, t)", categories.Types);

            house.Method =
                ReadCategory("Sale method", categories.Methods);

            house.SellerG =
                ReadCategory("Seller", categories.Sellers);

            // Numerical inputs
            house.Distance =
                ReadFloat("Distance from city centre (km)");

            house.Postcode =
                ReadFloat("Postcode");

            house.Bedroom2 =
                ReadFloat("Number of bedrooms");

            house.Bathroom =
                ReadFloat("Number of bathrooms");

            house.Car =
                ReadFloat("Number of car spaces");

            house.Landsize =
                ReadFloat("Land size (m2)");

            house.BuildingArea =
                ReadFloat("Building area (m2)");

            house.YearBuilt =
                ReadFloat("Year built");

            // Remaining categorical inputs
            house.CouncilArea =
                ReadCategory("Council area", categories.CouncilAreas);

            // Numerical inputs
            house.Lattitude =
                ReadFloat("Latitude");

            house.Longtitude =
                ReadFloat("Longitude");

            // Remaining categorical input
            house.Regionname =
                ReadCategory("Region", categories.RegionNames);

            // Numerical input
            house.Propertycount =
                ReadFloat("Property count in suburb");

            // Fields not used as model features
            house.Price = 0;
            house.Address = string.Empty;
            house.Date = string.Empty;

            // Generate prediction
            Console.WriteLine();
            Console.WriteLine("Generating prediction...");

            PredictionOutput prediction =
                predictionEngine.Predict(house);

            // Display prediction result
            Console.WriteLine();
            Console.WriteLine("================================================");
            Console.WriteLine("                PREDICTION RESULT");
            Console.WriteLine("================================================");

            Console.WriteLine(
                $"Estimated House Price: {prediction.PredictedPrice:N2} AUD"
            );

            Console.WriteLine();
            Console.WriteLine("Prediction completed successfully.");
        }

        // Load valid categorical values from the training CSV
        static CategoryOptions LoadCategoriesFromTrainingData(
            string trainingPath)
        {
            CategoryOptions categories = new CategoryOptions();

            using (TextFieldParser parser =
                   new TextFieldParser(trainingPath))
            {
                parser.TextFieldType = FieldType.Delimited;
                parser.SetDelimiters(",");
                parser.HasFieldsEnclosedInQuotes = true;
                parser.TrimWhiteSpace = true;

                // Read the CSV header
                string[]? header = parser.ReadFields();

                if (header == null)
                {
                    throw new Exception("The training CSV is empty.");
                }

                // Read every record
                while (!parser.EndOfData)
                {
                    string[]? fields = parser.ReadFields();

                    if (fields == null || fields.Length < 21)
                    {
                        continue;
                    }

                    // Original dataset column indexes:
                    // 0  = Suburb
                    // 3  = Type
                    // 5  = Method
                    // 6  = SellerG
                    // 16 = CouncilArea
                    // 19 = Regionname

                    AddCategory(categories.Suburbs, fields[0]);

                    AddCategory(categories.Types, fields[3]);

                    AddCategory(categories.Methods, fields[5]);

                    AddCategory(categories.Sellers, fields[6]);

                    AddCategory(categories.CouncilAreas, fields[16]);

                    AddCategory(categories.RegionNames, fields[19]);
                }
            }

            // Check whether categories were loaded
            if (categories.Suburbs.Count == 0 ||
                categories.Types.Count == 0 ||
                categories.Methods.Count == 0 ||
                categories.Sellers.Count == 0 ||
                categories.CouncilAreas.Count == 0 ||
                categories.RegionNames.Count == 0)
            {
                throw new Exception(
                    "One or more categorical fields could not be loaded."
                );
            }

            return categories;
        }

        // Add a category to the dictionary
        static void AddCategory(
            Dictionary<string, string> categories,
            string value)
        {
            if (string.IsNullOrWhiteSpace(value))
            {
                return;
            }

            value = value.Trim();

            // Ignore missing-value markers
            if (value == "#N/A")
            {
                return;
            }

            // Store the original dataset value
            if (!categories.ContainsKey(value))
            {
                categories.Add(value, value);
            }
        }

        // Ask for a categorical value and validate it
        static string ReadCategory(
            string fieldName,
            Dictionary<string, string> validCategories)
        {
            while (true)
            {
                Console.Write($"{fieldName}: ");

                string input = Console.ReadLine()?.Trim() ?? "";

                // Dictionary uses a case-insensitive comparison
                if (validCategories.TryGetValue(
                        input,
                        out string? matchingCategory)
                    && matchingCategory != null)
                {
                    // Return the original spelling from the dataset
                    return matchingCategory;
                }

                Console.WriteLine();
                Console.WriteLine(
                    $"Invalid {fieldName}. Please enter a valid value."
                );

                Console.WriteLine();
                Console.WriteLine("Examples of valid values:");

                int count = 0;

                foreach (string category in validCategories.Keys)
                {
                    Console.WriteLine($"- {category}");

                    count++;

                    if (count >= 12)
                    {
                        break;
                    }
                }

                Console.WriteLine();
            }
        }

        // Ask for a numerical value and validate it
        static float ReadFloat(string fieldName)
        {
            while (true)
            {
                Console.Write($"{fieldName}: ");

                string input = Console.ReadLine()?.Trim() ?? "";

                if (float.TryParse(
                        input,
                        NumberStyles.Float,
                        CultureInfo.InvariantCulture,
                        out float value)
                    && !float.IsNaN(value)
                    && !float.IsInfinity(value))
                {
                    return value;
                }

                Console.WriteLine();
                Console.WriteLine(
                    "Invalid number. Please enter a numerical value."
                );

                Console.WriteLine(
                    "Use a decimal point (.) instead of a comma."
                );

                Console.WriteLine();
            }
        }
    }

    // Stores valid categorical values
    public class CategoryOptions
    {
        public Dictionary<string, string> Suburbs { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);

        public Dictionary<string, string> Types { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);

        public Dictionary<string, string> Methods { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);

        public Dictionary<string, string> Sellers { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);

        public Dictionary<string, string> CouncilAreas { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);

        public Dictionary<string, string> RegionNames { get; set; }
            = new Dictionary<string, string>(
                StringComparer.OrdinalIgnoreCase);
    }

    // Original dataset schema
    public class HouseData
    {
        [LoadColumn(0)]
        public string Suburb { get; set; } = string.Empty;

        [LoadColumn(1)]
        public string Address { get; set; } = string.Empty;

        [LoadColumn(2)]
        public float Rooms { get; set; }

        [LoadColumn(3)]
        public string Type { get; set; } = string.Empty;

        [LoadColumn(4)]
        public float Price { get; set; }

        [LoadColumn(5)]
        public string Method { get; set; } = string.Empty;

        [LoadColumn(6)]
        public string SellerG { get; set; } = string.Empty;

        [LoadColumn(7)]
        public string Date { get; set; } = string.Empty;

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
        public string CouncilArea { get; set; } = string.Empty;

        [LoadColumn(17)]
        public float Lattitude { get; set; }

        [LoadColumn(18)]
        public float Longtitude { get; set; }

        [LoadColumn(19)]
        public string Regionname { get; set; } = string.Empty;

        [LoadColumn(20)]
        public float Propertycount { get; set; }
    }

    // Prediction output
    public class PredictionOutput
    {
        [ColumnName("Score")]
        public float PredictedPrice { get; set; }
    }
}