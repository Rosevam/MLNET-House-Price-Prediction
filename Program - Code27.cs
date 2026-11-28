using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HousePricePrediction
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // System Testing

            MLContext mlContext = new MLContext(seed: 42);

            int passedTests = 0;
            int totalTests = 0;

            void ReportTest(string testName, bool passed)
            {
                totalTests++;

                if (passed)
                {
                    passedTests++;
                    Console.WriteLine($"[PASS] {testName}");
                }
                else
                {
                    Console.WriteLine($"[FAIL] {testName}");
                }
            }

            Console.WriteLine("==============================================");
            Console.WriteLine("              SYSTEM TESTING");
            Console.WriteLine("==============================================");

            // Define path files

            string dataFolder = Path.GetFullPath(
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "..", "..", "..",
                    "Data",
                    "Corrected_Data"));

            string modelPath = Path.Combine(
                dataFolder,
                "LightGBM_FinalModel.zip");

            string testingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Testing_Final.csv");

            // model file existence testing

            bool modelExists = File.Exists(modelPath);

            ReportTest(
                "Saved model file exists",
                modelExists);

            if (!modelExists)
            {
                Console.WriteLine();
                Console.WriteLine("System testing stopped.");
                Console.ReadLine();
                return;
            }

            // dataset existence testing

            bool datasetExists = File.Exists(testingPath);

            ReportTest(
                "Testing dataset file exists",
                datasetExists);

            if (!datasetExists)
            {
                Console.WriteLine();
                Console.WriteLine("System testing stopped.");
                Console.ReadLine();
                return;
            }

            // load saved model

            ITransformer trainedModel = null!;

            bool modelLoaded = false;

            try
            {
                trainedModel = mlContext.Model.Load(
                    modelPath,
                    out DataViewSchema modelSchema);

                modelLoaded = true;
            }
            catch (Exception ex)
            {
                Console.WriteLine(
                    $"Model loading error: {ex.Message}");
            }

            ReportTest(
                "Saved model loads successfully",
                modelLoaded);

            if (!modelLoaded)
            {
                Console.WriteLine();
                Console.WriteLine("System testing stopped.");
                Console.ReadLine();
                return;
            }

            // load testing dataset

            IDataView testData;

            try
            {
                testData =
                    mlContext.Data.LoadFromTextFile<HouseData>(
                        testingPath,
                        hasHeader: true,
                        separatorChar: ',',
                        allowQuoting: true);
            }
            catch (Exception ex)
            {
                Console.WriteLine(
                    $"Dataset loading error: {ex.Message}");

                ReportTest(
                    "Testing dataset loads successfully",
                    false);

                Console.ReadLine();
                return;
            }

            // Read records using CreateEnumerable
            List<HouseData> testRecords =
                mlContext.Data.CreateEnumerable<HouseData>(
                    testData,
                    reuseRowObject: false)
                .ToList();

            bool datasetLoaded = testRecords.Count > 0;

            ReportTest(
                "Testing dataset loads successfully",
                datasetLoaded);

            Console.WriteLine(
                $"Testing records loaded: {testRecords.Count}");

            // generate predictions

            IDataView predictions =
                trainedModel.Transform(testData);

            List<PredictionOutput> predictionResults =
                mlContext.Data.CreateEnumerable<PredictionOutput>(
                    predictions,
                    reuseRowObject: false)
                .ToList();

            bool predictionsGenerated =
                predictionResults.Count == testRecords.Count
                && predictionResults.Count > 0;

            ReportTest(
                "Predictions generated for all testing records",
                predictionsGenerated);

            Console.WriteLine(
                $"Predictions generated: {predictionResults.Count}");

            // validate predictions

            bool validPredictions = predictionResults.All(
                result =>
                    !float.IsNaN(result.PredictedPrice)
                    && !float.IsInfinity(result.PredictedPrice)
                    && result.PredictedPrice >= 0);

            ReportTest(
                "All predicted prices are valid numerical values",
                validPredictions);

            // validate actual price value

            bool validActualPrices = predictionResults.All(
                result =>
                    !float.IsNaN(result.ActualPrice)
                    && !float.IsInfinity(result.ActualPrice)
                    && result.ActualPrice > 0);

            ReportTest(
                "Actual price values are valid",
                validActualPrices);

            // evaluate model perforamnce

            var metrics = mlContext.Regression.Evaluate(
                predictions,
                labelColumnName: "Price",
                scoreColumnName: "Score");

            bool validMetrics =
                !double.IsNaN(metrics.MeanAbsoluteError)
                && !double.IsNaN(metrics.RootMeanSquaredError)
                && !double.IsNaN(metrics.RSquared)
                && !double.IsInfinity(metrics.MeanAbsoluteError)
                && !double.IsInfinity(metrics.RootMeanSquaredError)
                && !double.IsInfinity(metrics.RSquared);

            ReportTest(
                "Evaluation metrics calculated successfully",
                validMetrics);

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          MODEL PERFORMANCE");
            Console.WriteLine("==============================================");

            Console.WriteLine(
                $"MAE:  {metrics.MeanAbsoluteError:N2} AUD");

            Console.WriteLine(
                $"RMSE: {metrics.RootMeanSquaredError:N2} AUD");

            Console.WriteLine(
                $"R²:   {metrics.RSquared:F4}");

            // final system test summary

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          SYSTEM TEST SUMMARY");
            Console.WriteLine("==============================================");

            Console.WriteLine(
                $"Tests passed: {passedTests}/{totalTests}");

            if (passedTests == totalTests)
            {
                Console.WriteLine(
                    "Overall result: ALL TESTS PASSED");
            }
            else
            {
                Console.WriteLine(
                    "Overall result: SOME TESTS FAILED");
            }

            Console.WriteLine();
            Console.WriteLine("System testing completed.");

            Console.ReadLine();
        }
    }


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

    // prediction output

    public class PredictionOutput
    {
        [ColumnName("Price")]
        public float ActualPrice { get; set; }

        [ColumnName("Score")]
        public float PredictedPrice { get; set; }
    }
}