package com.example.crisisconnect

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.example.crisisconnect.ui.theme.CrisisConnectTheme
import io.ktor.client.HttpClient
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            CrisisConnectTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    CiroOperatorScreen()
                }
            }
        }
    }
}

@Composable
@OptIn(ExperimentalMaterial3Api::class)
private fun CiroOperatorScreen() {
    val json = remember {
        Json {
            ignoreUnknownKeys = true
            prettyPrint = true
        }
    }
    val client = remember {
        HttpClient(CIO) {
            install(ContentNegotiation) { json(json) }
        }
    }
    val baseUrl = "https://ciro-google-ai-hackathon.onrender.com"
    val scope = rememberCoroutineScope()

    var area by remember { mutableStateOf("G-10") }
    var userReport by remember { mutableStateOf("Flash flood in G-10, vehicles are stranded.") }
    var socialPostsRaw by remember {
        mutableStateOf("Heavy rainfall warning near G-10\nTraffic congestion spike reported.")
    }
    var detectionSummary by remember { mutableStateOf("") }
    var actionSummary by remember { mutableStateOf("") }
    var simulationSummary by remember { mutableStateOf("") }
    var timelineSummary by remember { mutableStateOf("") }
    var errorMessage by remember { mutableStateOf("") }
    var running by remember { mutableStateOf(false) }

    suspend fun postJson(url: String, body: JsonObject): String {
        return client.post(url) {
            contentType(ContentType.Application.Json)
            setBody(json.encodeToString(body))
        }.bodyAsText()
    }

    fun parseIncidentId(raw: String): String {
        return json.parseToJsonElement(raw).jsonObject["incident_id"]?.jsonPrimitive?.content.orEmpty()
    }

    fun parseDetection(raw: String): String {
        val root = json.parseToJsonElement(raw).jsonObject
        val incidentType = root["incident_type"]?.jsonPrimitive?.content ?: "unknown"
        val severity = root["severity"]?.jsonPrimitive?.content ?: "unknown"
        val confidence = root["confidence"]?.jsonPrimitive?.content ?: "0"
        val affectedArea = root["affected_area"]?.jsonPrimitive?.content ?: area
        return "Type: $incidentType\nSeverity: $severity\nConfidence: $confidence\nArea: $affectedArea"
    }

    fun parsePlan(raw: String): String {
        val planArray = json.parseToJsonElement(raw).jsonObject["plan"]?.jsonArray ?: JsonArray(emptyList())
        return planArray.joinToString("\n\n") { item ->
            val obj = item.jsonObject
            val priority = obj["priority"]?.jsonPrimitive?.content ?: "?"
            val action = obj["action"]?.jsonPrimitive?.content ?: "unknown"
            val rationale = obj["rationale"]?.jsonPrimitive?.content ?: ""
            "P$priority $action\n$rationale"
        }
    }

    fun parseSimulation(raw: String): String {
        val root = json.parseToJsonElement(raw).jsonObject
        val logs = root["execution_logs"]?.jsonArray ?: JsonArray(emptyList())
        return logs.joinToString("\n") { entry ->
            val obj = entry.jsonObject
            "${obj["action"]?.jsonPrimitive?.content ?: "action"} -> ${obj["status"]?.jsonPrimitive?.content ?: "status"}"
        }
    }

    fun parseTimeline(raw: String): String {
        val timeline = json.parseToJsonElement(raw).jsonObject["timeline"]?.jsonArray ?: JsonArray(emptyList())
        return timeline.joinToString("\n") { entry ->
            val obj = entry.jsonObject
            val step = obj["step"]?.jsonPrimitive?.content ?: "step"
            val agent = obj["agent"]?.jsonPrimitive?.content ?: "agent"
            "$step ($agent)"
        }
    }

    Scaffold(topBar = { TopAppBar(title = { Text("CIRO Operator Console") }) }) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OutlinedTextField(
                value = area,
                onValueChange = { area = it },
                label = { Text("Affected Area") },
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = userReport,
                onValueChange = { userReport = it },
                label = { Text("Primary Report") },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(120.dp),
            )
            OutlinedTextField(
                value = socialPostsRaw,
                onValueChange = { socialPostsRaw = it },
                label = { Text("Social Posts (one per line)") },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(130.dp),
            )

            Button(
                enabled = !running,
                onClick = {
                    running = true
                    errorMessage = ""
                    detectionSummary = ""
                    actionSummary = ""
                    simulationSummary = ""
                    timelineSummary = ""

                    scope.launch {
                        try {
                            val socialPosts = socialPostsRaw
                                .lines()
                                .map { it.trim() }
                                .filter { it.isNotBlank() }
                            val ingestPayload = buildJsonObject {
                                put("area", area)
                                put("user_report", userReport)
                                put("use_mock_data", true)
                                put(
                                    "social_posts",
                                    buildJsonArray {
                                        socialPosts.forEach { post -> add(JsonPrimitive(post)) }
                                    },
                                )
                            }
                            val ingestRaw = postJson("$baseUrl/v1/signals/ingest", ingestPayload)
                            val incidentId = parseIncidentId(ingestRaw)
                            if (incidentId.isBlank()) {
                                throw IllegalStateException("Backend did not return incident_id.")
                            }

                            val incidentBody = buildJsonObject { put("incident_id", incidentId) }
                            val detectRaw = postJson("$baseUrl/v1/incidents/detect", incidentBody)
                            val planRaw = postJson("$baseUrl/v1/actions/plan", incidentBody)
                            val simulateRaw = postJson("$baseUrl/v1/actions/simulate", incidentBody)
                            val timelineRaw = client.get("$baseUrl/v1/incidents/$incidentId/timeline").bodyAsText()

                            detectionSummary = parseDetection(detectRaw)
                            actionSummary = parsePlan(planRaw)
                            simulationSummary = parseSimulation(simulateRaw)
                            timelineSummary = parseTimeline(timelineRaw)
                        } catch (e: Exception) {
                            errorMessage = e.message ?: "Unknown error"
                        } finally {
                            running = false
                        }
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(if (running) "Running..." else "Run CIRO Orchestration")
            }

            if (errorMessage.isNotBlank()) {
                Text(text = "Error: $errorMessage", color = MaterialTheme.colorScheme.error)
            }
            if (detectionSummary.isNotBlank()) {
                OutputCard("Live Incident Card", detectionSummary)
            }
            if (actionSummary.isNotBlank()) {
                OutputCard("Recommended Actions", actionSummary)
            }
            if (simulationSummary.isNotBlank()) {
                OutputCard("Simulation Results", simulationSummary)
            }
            if (timelineSummary.isNotBlank()) {
                OutputCard("Antigravity Trace", timelineSummary)
            }
        }
    }
}

@Composable
private fun OutputCard(title: String, body: String) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(text = title, style = MaterialTheme.typography.titleMedium)
            Text(text = body, style = MaterialTheme.typography.bodyMedium)
        }
    }
}
