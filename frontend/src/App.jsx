import { useEffect, useState } from "react";

import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Container,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";


function App() {

  const [description, setDescription] = useState("");
  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [history, setHistory] = useState([]);


  // =========================
  // Load prediction history
  // =========================

  const fetchHistory = async () => {

    try {

      const response = await fetch(
        "http://127.0.0.1:8000/history"
      );

      if (!response.ok) {
        throw new Error("Could not load history");
      }

      const data = await response.json();

      setHistory(data);

    } catch (error) {

      console.error(
        "History loading error:",
        error
      );
    }
  };


  // Load history when page opens
  useEffect(() => {

    fetchHistory();

  }, []);


  // =========================
  // Predict bug severity
  // =========================

  const predictSeverity = async () => {

    if (!description.trim()) {

      setError(
        "Please enter a bug description."
      );

      return;
    }


    setLoading(true);
    setError("");
    setResult(null);


    try {

      const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify({
            description: description,
          }),
        }
      );


      if (!response.ok) {
        throw new Error("Prediction failed");
      }


      const data = await response.json();

      setResult(data);


      // Refresh MongoDB history
      await fetchHistory();


    } catch (error) {

      setError(
        "Unable to connect to AI BugSense backend. Make sure FastAPI is running."
      );

    } finally {

      setLoading(false);
    }
  };


  // =========================
  // Severity chip colours
  // =========================

  const getSeverityColor = (severity) => {

    switch (severity?.toLowerCase()) {

      case "blocker":
        return "error";

      case "critical":
        return "error";

      case "major":
        return "warning";

      case "minor":
        return "info";

      case "normal":
        return "success";

      case "trivial":
        return "default";

      default:
        return "default";
    }
  };


  // =========================
  // Format date
  // =========================

  const formatDate = (timestamp) => {

    if (!timestamp) {
      return "-";
    }

    return new Date(
      timestamp
    ).toLocaleString();
  };


  return (

    <Box
      sx={{
        minHeight: "100vh",
        background:
          "linear-gradient(135deg, #eef2ff 0%, #f8fafc 100%)",

        py: 7,
      }}
    >

      <Container maxWidth="lg">


        {/* =========================
            HEADER
        ========================= */}

        <Box
          textAlign="center"
          mb={5}
        >

          <Typography
            variant="h3"
            fontWeight="bold"
            sx={{
              color: "#1e293b",
              mb: 1,
            }}
          >
            AI BugSense
          </Typography>


          <Typography
            variant="h6"
            sx={{
              color: "#64748b",
              fontWeight: 400,
            }}
          >
            AI-Powered Software Bug Severity Prediction
          </Typography>

        </Box>


        {/* =========================
            BUG INPUT CARD
        ========================= */}

        <Card
          elevation={4}
          sx={{
            borderRadius: 4,
          }}
        >

          <CardContent
            sx={{
              p: 4,
            }}
          >

            <Typography
              variant="h5"
              fontWeight="bold"
              mb={1}
            >
              Analyze Bug Report
            </Typography>


            <Typography
              variant="body1"
              color="text.secondary"
              mb={3}
            >
              Enter a software bug description and let
              the trained machine learning model
              predict its severity.
            </Typography>


            <TextField
              label="Bug Description"
              placeholder="Example: Application crashes when opening a PDF file..."
              multiline
              rows={5}
              fullWidth

              value={description}

              onChange={(event) =>
                setDescription(
                  event.target.value
                )
              }

              sx={{
                mb: 3,
              }}
            />


            <Button
              variant="contained"
              size="large"
              fullWidth

              onClick={predictSeverity}

              disabled={loading}

              sx={{
                py: 1.5,
                fontWeight: "bold",
                borderRadius: 2,
              }}
            >

              {loading ? (

                <CircularProgress
                  size={25}
                  color="inherit"
                />

              ) : (

                "Analyze Bug"

              )}

            </Button>


            {error && (

              <Alert
                severity="error"
                sx={{
                  mt: 3,
                }}
              >

                {error}

              </Alert>

            )}

          </CardContent>

        </Card>


        {/* =========================
            PREDICTION RESULT
        ========================= */}

        {result && (

          <Card
            elevation={4}
            sx={{
              mt: 4,
              borderRadius: 4,
            }}
          >

            <CardContent
              sx={{
                p: 4,
              }}
            >

              <Typography
                variant="h5"
                fontWeight="bold"
                mb={3}
              >
                Prediction Result
              </Typography>


              <Box
                sx={{
                  display: "flex",
                  justifyContent:
                    "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 3,
                }}
              >


                <Box>

                  <Typography
                    variant="body2"
                    color="text.secondary"
                  >
                    Predicted Severity
                  </Typography>


                  <Chip
                    label={
                      result.severity.toUpperCase()
                    }

                    color={
                      getSeverityColor(
                        result.severity
                      )
                    }

                    sx={{
                      mt: 1,
                      fontWeight: "bold",
                      fontSize: "1rem",
                    }}
                  />

                </Box>


                <Box>

                  <Typography
                    variant="body2"
                    color="text.secondary"
                  >
                    Confidence
                  </Typography>


                  <Typography
                    variant="h4"
                    fontWeight="bold"
                    sx={{
                      mt: 1,
                      color: "#2563eb",
                    }}
                  >

                    {(
                      result.confidence * 100
                    ).toFixed(2)}
                    %

                  </Typography>

                </Box>

              </Box>

            </CardContent>

          </Card>

        )}


        {/* =========================
            PREDICTION HISTORY
        ========================= */}

        <Card
          elevation={4}
          sx={{
            mt: 4,
            borderRadius: 4,
          }}
        >

          <CardContent
            sx={{
              p: 4,
            }}
          >

            <Box
              sx={{
                display: "flex",
                justifyContent:
                  "space-between",
                alignItems: "center",
                mb: 3,
              }}
            >

              <Box>

                <Typography
                  variant="h5"
                  fontWeight="bold"
                >
                  Prediction History
                </Typography>


                <Typography
                  variant="body2"
                  color="text.secondary"
                  mt={0.5}
                >
                  Previous bug predictions stored
                  in MongoDB Atlas
                </Typography>

              </Box>


              <Button
                variant="outlined"
                onClick={fetchHistory}
              >
                Refresh
              </Button>

            </Box>


            {history.length === 0 ? (

              <Typography
                color="text.secondary"
              >
                No prediction history available.
              </Typography>

            ) : (

              <TableContainer
                component={Paper}
                variant="outlined"
              >

                <Table>

                  <TableHead>

                    <TableRow>

                      <TableCell>
                        <strong>
                          Bug Description
                        </strong>
                      </TableCell>

                      <TableCell>
                        <strong>
                          Severity
                        </strong>
                      </TableCell>

                      <TableCell>
                        <strong>
                          Confidence
                        </strong>
                      </TableCell>

                      <TableCell>
                        <strong>
                          Date / Time
                        </strong>
                      </TableCell>

                    </TableRow>

                  </TableHead>


                  <TableBody>

                    {history.map(
                      (record) => (

                        <TableRow
                          key={record.id}
                          hover
                        >

                          <TableCell
                            sx={{
                              maxWidth: 400,
                            }}
                          >
                            {record.description}
                          </TableCell>


                          <TableCell>

                            <Chip
                              label={
                                record.severity.toUpperCase()
                              }

                              color={
                                getSeverityColor(
                                  record.severity
                                )
                              }

                              size="small"

                              sx={{
                                fontWeight:
                                  "bold",
                              }}
                            />

                          </TableCell>


                          <TableCell>

                            {(
                              record.confidence *
                              100
                            ).toFixed(2)}
                            %

                          </TableCell>


                          <TableCell>

                            {formatDate(
                              record.timestamp
                            )}

                          </TableCell>

                        </TableRow>

                      )
                    )}

                  </TableBody>

                </Table>

              </TableContainer>

            )}

          </CardContent>

        </Card>


        {/* =========================
            FOOTER
        ========================= */}

        <Typography
          textAlign="center"
          color="text.secondary"
          mt={5}
          fontSize={14}
        >
          AI BugSense • Intelligent Bug Severity Analysis
        </Typography>


      </Container>

    </Box>
  );
}


export default App;