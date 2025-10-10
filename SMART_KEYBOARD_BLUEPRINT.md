# Smart Keyboard Blueprint - Context-Aware Typing Assistant

## Overview

Privacy-first Android keyboard using on-device semantic search for intelligent autocomplete. Built with Kotlin/Jetpack Compose/KMP + murkysql.

---

## Core Features

1. **Contextual Autocomplete** - Real-time suggestions based on typing patterns
2. **Smart Hover Panel** - 1-2 rows of contextual suggestions for trigger words
3. **Learning Engine** - Learns from typing & notifications (fully on-device)
4. **Privacy First** - No internet, all processing local

---

## Architecture

```
┌──────────────────────────────────────────┐
│  Keyboard UI (Jetpack Compose)           │
│  ├─ Key Layout                           │
│  ├─ Suggestions Bar                      │
│  └─ Hover Panel (1-2 rows)              │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│  Suggestion Engine (Kotlin)              │
│  ├─ Context Analyzer                     │
│  ├─ Pattern Matcher                      │
│  └─ Ranking Logic                        │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│  Storage & Search (Rust + Kotlin)        │
│  ├─ Embedding Generator (80MB model)     │
│  ├─ murkysql (Vector search)            │
│  └─ SQLite Database                      │
└──────────────────────────────────────────┘
```

---

## Database Schema

```sql
-- Learned phrases with embeddings
CREATE TABLE learned_phrases (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    embedding BLOB,  -- 384-dim vector
    frequency INTEGER DEFAULT 1,
    last_used TIMESTAMP,
    app_context TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User snippets
CREATE TABLE snippets (
    id INTEGER PRIMARY KEY,
    trigger TEXT UNIQUE,  -- e.g., "myemail"
    content TEXT NOT NULL,
    embedding BLOB,
    usage_count INTEGER DEFAULT 0
);

-- Vector indexes
CREATE INDEX idx_phrases_vector ON learned_phrases 
USING murkysql_hnsw(embedding)
WITH (dimension = 384, metric = 'cosine', m = 16);
```

---

## Key Implementations

### 1. Real-Time Suggestions

```kotlin
fun getSuggestions(partialText: String): List<Suggestion> {
    // Fast prefix matching (<1ms)
    val prefixMatches = db.query(
        "SELECT text FROM learned_phrases WHERE text LIKE ? ORDER BY frequency DESC LIMIT 3",
        "$partialText%"
    )
    
    // Semantic fallback if needed
    if (prefixMatches.size < 3) {
        val embedding = generateEmbedding(partialText)
        return db.query(
            """SELECT text, murkysql_distance(embedding, ?, 'cosine') as score
               FROM learned_phrases WHERE score < 0.3 ORDER BY score LIMIT 3""",
            embedding
        )
    }
    
    return prefixMatches
}
```

**Target:** <10ms response

### 2. Hover Panel UI

```kotlin
@Composable
fun HoverPanel(suggestions: List<Suggestion>, onSelect: (Suggestion) -> Unit) {
    AnimatedVisibility(visible = suggestions.isNotEmpty()) {
        LazyRow(
            modifier = Modifier.fillMaxWidth().height(intrinsicSize = IntrinsicSize.Min)
        ) {
            items(suggestions.take(6)) { suggestion ->
                AssistChip(
                    onClick = { onSelect(suggestion) },
                    label = { Text(suggestion.text) }
                )
            }
        }
    }
}
```

**Triggers:** "email", "phone", "address", "resume" + custom snippets

### 3. Learning Engine

```kotlin
fun onTextCommitted(text: String, appContext: String) {
    if (!shouldLearn(text)) return
    
    val embedding = generateEmbedding(text)
    
    // Check for similar existing phrase
    val similar = db.query(
        """SELECT id FROM learned_phrases 
           WHERE murkysql_distance(embedding, ?, 'cosine') < 0.1 LIMIT 1""",
        embedding
    )
    
    if (similar != null) {
        db.execute("UPDATE learned_phrases SET frequency = frequency + 1 WHERE id = ?", similar.id)
    } else {
        db.execute(
            "INSERT INTO learned_phrases (text, embedding, app_context) VALUES (?, ?, ?)",
            text, embedding, appContext
        )
    }
}
```

### 4. Privacy Filters

```kotlin
fun shouldLearn(text: String, inputType: Int): Boolean {
    // Filter passwords
    if (inputType == InputType.TYPE_TEXT_VARIATION_PASSWORD) return false
    
    // Filter credit cards
    if (text.matches(Regex("\\d{4}[\\s-]?\\d{4}[\\s-]?\\d{4}[\\s-]?\\d{4}"))) return false
    
    // Filter SSN
    if (text.matches(Regex("\\d{3}-\\d{2}-\\d{4}"))) return false
    
    return true
}
```

---

## Tech Stack

```kotlin
// build.gradle.kts
dependencies {
    // Compose
    implementation("androidx.compose.ui:ui:1.5.0")
    implementation("androidx.compose.material3:material3:1.1.0")
    
    // Keyboard
    implementation("androidx.inputmethod:inputmethod:1.0.0")
    
    // murkysql
    implementation("com.github.yourusername:murkysql-android:0.1.0")
    
    // Embeddings (ONNX Runtime)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.16.0")
    
    // Coroutines
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
}
```

**Embedding Model:** all-MiniLM-L6-v2 (80MB, 384 dims)

---

## Performance Targets

| Operation | Target | Acceptable |
|-----------|--------|------------|
| Suggestion generation | <10ms | <30ms |
| Embedding generation | <50ms | <100ms |
| Vector search (1K phrases) | <5ms | <20ms |
| Vector search (100K phrases) | <20ms | <50ms |

---

## Project Structure

```
app/src/main/kotlin/com/yourapp/keyboard/
├── service/
│   ├── KeyboardService.kt          # Main IME
│   └── NotificationListener.kt     # Learn from notifications
├── ui/
│   ├── KeyboardLayout.kt           # Main UI
│   ├── SuggestionsBar.kt           # Top bar
│   ├── HoverPanel.kt               # Context panel
│   └── SettingsScreen.kt           # Settings
├── engine/
│   ├── SuggestionEngine.kt         # Core logic
│   ├── TypingLearner.kt            # Learning
│   ├── EmbeddingGenerator.kt       # Embeddings
│   └── ContextAnalyzer.kt          # Context
├── data/
│   ├── Database.kt                 # SQLite + murkysql
│   ├── models/                     # Data classes
│   └── repositories/               # Data access
└── utils/
    └── PrivacyFilters.kt           # Security
```

---

## Development Roadmap

### Phase 1: MVP (4-6 weeks)
- Basic QWERTY keyboard layout
- Simple prefix autocomplete
- Manual snippet creation
- Settings screen
- Privacy filters

### Phase 2: Smart Features (4-6 weeks)
- Integrate murkysql for vector search
- Add embedding generation
- Implement learning engine
- Build hover panel UI
- Context awareness

### Phase 3: Polish (2-4 weeks)
- Animations & themes
- Performance optimization
- Edge case handling
- Beta testing

---

## Getting Started

### 1. Build murkysql for Android
```bash
cd murkysql
rustup target add aarch64-linux-android
cargo build --release --target aarch64-linux-android
```

### 2. Create Android Project
```bash
# In Android Studio: New Project → Empty Compose Activity
```

### 3. Add murkysql
```bash
mkdir -p app/src/main/jniLibs/arm64-v8a
cp target/aarch64-linux-android/release/libmurkysql.so app/src/main/jniLibs/arm64-v8a/
```

### 4. Download Embedding Model
```bash
wget https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx
mv model.onnx app/src/main/assets/
```

### 5. Implement Basic Keyboard
```kotlin
class SmartKeyboardService : InputMethodService() {
    override fun onCreateInputView(): View {
        return ComposeView(this).apply {
            setContent {
                SmartKeyboardTheme {
                    KeyboardLayout(
                        onKeyPress = { key -> 
                            currentInputConnection.commitText(key, 1) 
                        }
                    )
                }
            }
        }
    }
}
```

---

## Privacy & Security

**What's Stored:**
- ✅ Typed text (on-device only)
- ✅ Learned phrases
- ✅ Usage frequency
- ✅ App context (package names)

**What's NOT Stored:**
- ❌ Passwords
- ❌ Credit cards
- ❌ SSNs
- ❌ Private URLs

**Permissions:**
```xml
<uses-permission android:name="android.permission.BIND_INPUT_METHOD" />
<uses-permission android:name="android.permission.BIND_NOTIFICATION_LISTENER_SERVICE" />
<!-- NO INTERNET PERMISSION -->
```

---

## Success Metrics

- Suggestion latency: <30ms p95
- Crash-free rate: >99.5%
- Memory usage: <100MB
- Battery impact: <2% per day
- Data stays on-device: 100%

---

## Key Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| Memory usage | f16 quantization, lazy loading, LRU cache |
| Latency | Prefix first, semantic fallback, caching |
| Privacy concerns | No internet permission, open source, clear policy |
| Android limitations | Compose for custom UI, test on multiple devices |

---

## Next Steps

1. Set up dev environment (Android Studio + Rust)
2. Build basic keyboard (QWERTY + text I/O)
3. Integrate murkysql (load extension, test search)
4. Add embeddings (ONNX model integration)
5. Implement learning (capture typing, store phrases)
6. Polish UI (suggestions bar, hover panel, settings)

---

## Resources

- [Android Keyboard API](https://developer.android.com/guide/topics/text/creating-input-method)
- [Jetpack Compose](https://developer.android.com/jetpack/compose)
- [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/)
- [Sentence Transformers](https://www.sbert.net/)

**Inspiration:** SwiftKey, Gboard, Grammarly Keyboard, FlorisBoard

---

## Detailed Implementation Guide

### Step 1: Set Up Android Keyboard Service

```kotlin
// AndroidManifest.xml
<service
    android:name=".service.SmartKeyboardService"
    android:label="@string/keyboard_name"
    android:permission="android.permission.BIND_INPUT_METHOD"
    android:exported="true">
    <intent-filter>
        <action android:name="android.view.InputMethod" />
    </intent-filter>
    <meta-data
        android:name="android.view.im"
        android:resource="@xml/method" />
</service>
```

```xml
<!-- res/xml/method.xml -->
<input-method xmlns:android="http://schemas.android.com/apk/res/android"
    android:settingsActivity="com.yourapp.keyboard.SettingsActivity"
    android:isDefault="true" />
```

```kotlin
// SmartKeyboardService.kt
class SmartKeyboardService : InputMethodService() {
    private lateinit var viewModel: KeyboardViewModel
    private var currentInputConnection: InputConnection? = null
    
    override fun onCreate() {
        super.onCreate()
        viewModel = KeyboardViewModel(
            database = KeyboardDatabase.getInstance(this),
            embeddingGenerator = EmbeddingGenerator(this)
        )
    }
    
    override fun onCreateInputView(): View {
        return ComposeView(this).apply {
            setContent {
                SmartKeyboardTheme {
                    KeyboardScreen(
                        viewModel = viewModel,
                        onKeyPress = ::handleKeyPress,
                        onSuggestionSelected = ::handleSuggestionSelected
                    )
                }
            }
        }
    }
    
    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        currentInputConnection = currentInputConnection
        viewModel.onInputStarted(attribute)
    }
    
    private fun handleKeyPress(key: String) {
        when (key) {
            "BACKSPACE" -> currentInputConnection?.deleteSurroundingText(1, 0)
            "SPACE" -> {
                currentInputConnection?.commitText(" ", 1)
                viewModel.onWordCompleted()
            }
            "ENTER" -> {
                currentInputConnection?.commitText("\n", 1)
                viewModel.onSentenceCompleted()
            }
            else -> {
                currentInputConnection?.commitText(key, 1)
                viewModel.onCharacterTyped(key)
            }
        }
    }
    
    private fun handleSuggestionSelected(suggestion: Suggestion) {
        val currentText = viewModel.getCurrentPartialWord()
        currentInputConnection?.deleteSurroundingText(currentText.length, 0)
        currentInputConnection?.commitText(suggestion.text, 1)
        viewModel.onSuggestionAccepted(suggestion)
    }
}
```

### Step 2: Implement Embedding Generator

```kotlin
// EmbeddingGenerator.kt
class EmbeddingGenerator(private val context: Context) {
    private val ortEnvironment = OrtEnvironment.getEnvironment()
    private val ortSession: OrtSession
    private val tokenizer: Tokenizer
    
    init {
        // Load ONNX model
        val modelBytes = context.assets.open("all-MiniLM-L6-v2.onnx").readBytes()
        ortSession = ortEnvironment.createSession(modelBytes)
        
        // Load tokenizer
        tokenizer = Tokenizer.fromPretrained("sentence-transformers/all-MiniLM-L6-v2")
    }
    
    fun encode(text: String): FloatArray {
        // Tokenize
        val encoding = tokenizer.encode(text)
        val inputIds = encoding.ids.map { it.toLong() }.toLongArray()
        val attentionMask = encoding.attentionMask.map { it.toLong() }.toLongArray()
        
        // Create tensors
        val inputShape = longArrayOf(1, inputIds.size.toLong())
        val inputIdsTensor = OnnxTensor.createTensor(ortEnvironment, 
            LongBuffer.wrap(inputIds), inputShape)
        val attentionMaskTensor = OnnxTensor.createTensor(ortEnvironment,
            LongBuffer.wrap(attentionMask), inputShape)
        
        // Run inference
        val inputs = mapOf(
            "input_ids" to inputIdsTensor,
            "attention_mask" to attentionMaskTensor
        )
        val outputs = ortSession.run(inputs)
        
        // Extract embeddings (mean pooling)
        val embeddings = outputs[0].value as Array<Array<FloatArray>>
        return meanPooling(embeddings[0], encoding.attentionMask)
    }
    
    private fun meanPooling(tokenEmbeddings: Array<FloatArray>, attentionMask: IntArray): FloatArray {
        val embeddingDim = tokenEmbeddings[0].size
        val result = FloatArray(embeddingDim)
        var sumMask = 0
        
        for (i in tokenEmbeddings.indices) {
            if (attentionMask[i] == 1) {
                for (j in 0 until embeddingDim) {
                    result[j] += tokenEmbeddings[i][j]
                }
                sumMask++
            }
        }
        
        // Normalize
        for (i in result.indices) {
            result[i] /= sumMask
        }
        
        // L2 normalize
        val norm = sqrt(result.sumOf { it * it }.toFloat())
        for (i in result.indices) {
            result[i] /= norm
        }
        
        return result
    }
    
    fun close() {
        ortSession.close()
        ortEnvironment.close()
    }
}
```

### Step 3: Database with murkysql Integration

```kotlin
// KeyboardDatabase.kt
class KeyboardDatabase private constructor(context: Context) {
    private val dbHelper: SQLiteOpenHelper
    private val db: SQLiteDatabase
    
    init {
        dbHelper = object : SQLiteOpenHelper(context, DB_NAME, null, DB_VERSION) {
            override fun onCreate(db: SQLiteDatabase) {
                // Load murkysql extension
                db.enableLoadExtension(true)
                db.loadExtension("libmurkysql")
                
                // Create tables
                db.execSQL("""
                    CREATE TABLE learned_phrases (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        text TEXT NOT NULL,
                        embedding BLOB,
                        frequency INTEGER DEFAULT 1,
                        last_used INTEGER,
                        app_context TEXT,
                        created_at INTEGER DEFAULT (strftime('%s', 'now'))
                    )
                """)
                
                db.execSQL("""
                    CREATE TABLE snippets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trigger TEXT UNIQUE,
                        content TEXT NOT NULL,
                        embedding BLOB,
                        usage_count INTEGER DEFAULT 0,
                        created_at INTEGER DEFAULT (strftime('%s', 'now'))
                    )
                """)
                
                // Create vector indexes
                db.execSQL("""
                    CREATE INDEX idx_phrases_vector ON learned_phrases 
                    USING murkysql_hnsw(embedding)
                    WITH (dimension = 384, metric = 'cosine', m = 16, ef_construction = 200)
                """)
            }
            
            override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
                // Handle migrations
            }
        }
        
        db = dbHelper.writableDatabase
    }
    
    fun searchSimilar(queryEmbedding: FloatArray, limit: Int = 5): List<LearnedPhrase> {
        val embeddingBlob = serializeEmbedding(queryEmbedding)
        
        val cursor = db.rawQuery("""
            SELECT id, text, frequency, last_used,
                   murkysql_distance(embedding, ?, 'cosine') as score
            FROM learned_phrases
            WHERE score < 0.4
            ORDER BY score ASC, frequency DESC
            LIMIT ?
        """, arrayOf(embeddingBlob, limit.toString()))
        
        return cursor.use { c ->
            buildList {
                while (c.moveToNext()) {
                    add(LearnedPhrase(
                        id = c.getLong(0),
                        text = c.getString(1),
                        frequency = c.getInt(2),
                        lastUsed = c.getLong(3),
                        score = c.getDouble(4)
                    ))
                }
            }
        }
    }
    
    fun learnPhrase(text: String, embedding: FloatArray, appContext: String) {
        val embeddingBlob = serializeEmbedding(embedding)
        
        // Check if similar phrase exists
        val similar = searchSimilar(embedding, limit = 1)
        
        if (similar.isNotEmpty() && similar[0].score < 0.1) {
            // Update existing
            db.execSQL("""
                UPDATE learned_phrases 
                SET frequency = frequency + 1, last_used = ?
                WHERE id = ?
            """, arrayOf(System.currentTimeMillis(), similar[0].id))
        } else {
            // Insert new
            db.execSQL("""
                INSERT INTO learned_phrases (text, embedding, app_context, last_used)
                VALUES (?, ?, ?, ?)
            """, arrayOf(text, embeddingBlob, appContext, System.currentTimeMillis()))
        }
    }
    
    fun addSnippet(trigger: String, content: String, embedding: FloatArray) {
        val embeddingBlob = serializeEmbedding(embedding)
        db.execSQL("""
            INSERT OR REPLACE INTO snippets (trigger, content, embedding)
            VALUES (?, ?, ?)
        """, arrayOf(trigger, content, embeddingBlob))
    }
    
    fun getSnippet(trigger: String): String? {
        val cursor = db.rawQuery(
            "SELECT content FROM snippets WHERE trigger = ?",
            arrayOf(trigger)
        )
        return cursor.use { if (it.moveToFirst()) it.getString(0) else null }
    }
    
    private fun serializeEmbedding(embedding: FloatArray): ByteArray {
        val buffer = ByteBuffer.allocate(embedding.size * 4)
        buffer.order(ByteOrder.LITTLE_ENDIAN)
        embedding.forEach { buffer.putFloat(it) }
        return buffer.array()
    }
    
    companion object {
        private const val DB_NAME = "smart_keyboard.db"
        private const val DB_VERSION = 1
        
        @Volatile
        private var instance: KeyboardDatabase? = null
        
        fun getInstance(context: Context): KeyboardDatabase {
            return instance ?: synchronized(this) {
                instance ?: KeyboardDatabase(context.applicationContext).also { instance = it }
            }
        }
    }
}

data class LearnedPhrase(
    val id: Long,
    val text: String,
    val frequency: Int,
    val lastUsed: Long,
    val score: Double
)
```

### Step 4: Keyboard ViewModel

```kotlin
// KeyboardViewModel.kt
class KeyboardViewModel(
    private val database: KeyboardDatabase,
    private val embeddingGenerator: EmbeddingGenerator
) : ViewModel() {
    
    private val _suggestions = MutableStateFlow<List<Suggestion>>(emptyList())
    val suggestions: StateFlow<List<Suggestion>> = _suggestions.asStateFlow()
    
    private val _hoverSuggestions = MutableStateFlow<List<Suggestion>>(emptyList())
    val hoverSuggestions: StateFlow<List<Suggestion>> = _hoverSuggestions.asStateFlow()
    
    private val _showHoverPanel = MutableStateFlow(false)
    val showHoverPanel: StateFlow<Boolean> = _showHoverPanel.asStateFlow()
    
    private var currentPartialWord = ""
    private var currentSentence = ""
    private var currentAppContext = ""
    
    private val suggestionJob: Job? = null
    
    fun onCharacterTyped(char: String) {
        currentPartialWord += char
        currentSentence += char
        
        // Update suggestions
        suggestionJob?.cancel()
        viewModelScope.launch {
            delay(50) // Debounce
            updateSuggestions()
        }
        
        // Check for triggers
        checkTriggers()
    }
    
    fun onWordCompleted() {
        if (currentPartialWord.isNotEmpty()) {
            // Learn the word
            viewModelScope.launch {
                learnPhrase(currentPartialWord)
            }
        }
        currentPartialWord = ""
        currentSentence += " "
        _suggestions.value = emptyList()
    }
    
    fun onSentenceCompleted() {
        if (currentSentence.trim().isNotEmpty()) {
            // Learn the sentence
            viewModelScope.launch {
                learnPhrase(currentSentence.trim())
            }
        }
        currentPartialWord = ""
        currentSentence = ""
        _suggestions.value = emptyList()
    }
    
    private suspend fun updateSuggestions() {
        if (currentPartialWord.length < 2) {
            _suggestions.value = emptyList()
            return
        }
        
        withContext(Dispatchers.IO) {
            // Generate embedding
            val embedding = embeddingGenerator.encode(currentPartialWord)
            
            // Search similar phrases
            val similar = database.searchSimilar(embedding, limit = 5)
            
            _suggestions.value = similar.map { phrase ->
                Suggestion(
                    text = phrase.text,
                    confidence = (1.0 - phrase.score).toFloat(),
                    source = SuggestionSource.SEMANTIC
                )
            }
        }
    }
    
    private fun checkTriggers() {
        val triggers = listOf("email", "phone", "address", "resume")
        
        for (trigger in triggers) {
            if (currentSentence.endsWith(trigger, ignoreCase = true)) {
                viewModelScope.launch {
                    loadHoverSuggestions(trigger)
                }
                break
            }
        }
        
        // Check custom snippets
        val snippet = database.getSnippet(currentPartialWord)
        if (snippet != null) {
            _hoverSuggestions.value = listOf(
                Suggestion(snippet, 1.0f, SuggestionSource.SNIPPET)
            )
            _showHoverPanel.value = true
        }
    }
    
    private suspend fun loadHoverSuggestions(trigger: String) {
        withContext(Dispatchers.IO) {
            val embedding = embeddingGenerator.encode(trigger)
            val similar = database.searchSimilar(embedding, limit = 6)
            
            _hoverSuggestions.value = similar.map { phrase ->
                Suggestion(phrase.text, (1.0 - phrase.score).toFloat(), SuggestionSource.CONTEXTUAL)
            }
            _showHoverPanel.value = true
        }
    }
    
    private suspend fun learnPhrase(text: String) {
        withContext(Dispatchers.IO) {
            if (!PrivacyFilters.shouldLearn(text)) return@withContext
            
            val embedding = embeddingGenerator.encode(text)
            database.learnPhrase(text, embedding, currentAppContext)
        }
    }
    
    fun onSuggestionAccepted(suggestion: Suggestion) {
        currentPartialWord = suggestion.text
        // Update usage stats
        viewModelScope.launch {
            // Increment frequency in database
        }
    }
    
    fun dismissHover() {
        _showHoverPanel.value = false
        _hoverSuggestions.value = emptyList()
    }
    
    fun getCurrentPartialWord() = currentPartialWord
}

data class Suggestion(
    val text: String,
    val confidence: Float,
    val source: SuggestionSource
)

enum class SuggestionSource {
    PREFIX, SEMANTIC, CONTEXTUAL, SNIPPET
}
```

### Step 5: UI Components

```kotlin
// KeyboardLayout.kt
@Composable
fun KeyboardScreen(
    viewModel: KeyboardViewModel,
    onKeyPress: (String) -> Unit,
    onSuggestionSelected: (Suggestion) -> Unit
) {
    val suggestions by viewModel.suggestions.collectAsState()
    val hoverSuggestions by viewModel.hoverSuggestions.collectAsState()
    val showHoverPanel by viewModel.showHoverPanel.collectAsState()
    
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surface)
    ) {
        // Suggestions bar
        if (suggestions.isNotEmpty()) {
            SuggestionsBar(
                suggestions = suggestions,
                onSuggestionClick = onSuggestionSelected
            )
        }
        
        // Hover panel
        AnimatedVisibility(
            visible = showHoverPanel,
            enter = slideInVertically(initialOffsetY = { -it }) + fadeIn(),
            exit = slideOutVertically(targetOffsetY = { -it }) + fadeOut()
        ) {
            HoverPanel(
                suggestions = hoverSuggestions,
                onSelect = onSuggestionSelected,
                onDismiss = { viewModel.dismissHover() }
            )
        }
        
        // Main keyboard
        QwertyLayout(onKeyPress = onKeyPress)
    }
}

@Composable
fun QwertyLayout(onKeyPress: (String) -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(4.dp)
    ) {
        // Row 1
        KeyRow(keys = listOf("Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"), onKeyPress)
        
        // Row 2
        KeyRow(keys = listOf("A", "S", "D", "F", "G", "H", "J", "K", "L"), onKeyPress)
        
        // Row 3
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            KeyButton(text = "⇧", modifier = Modifier.weight(1.5f), onClick = { /* Shift */ })
            KeyRow(keys = listOf("Z", "X", "C", "V", "B", "N", "M"), onKeyPress)
            KeyButton(text = "⌫", modifier = Modifier.weight(1.5f), onClick = { onKeyPress("BACKSPACE") })
        }
        
        // Row 4
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            KeyButton(text = "123", modifier = Modifier.weight(1f), onClick = { /* Numbers */ })
            KeyButton(text = "Space", modifier = Modifier.weight(5f), onClick = { onKeyPress("SPACE") })
            KeyButton(text = "↵", modifier = Modifier.weight(1f), onClick = { onKeyPress("ENTER") })
        }
    }
}

@Composable
fun RowScope.KeyRow(keys: List<String>, onKeyPress: (String) -> Unit) {
    keys.forEach { key ->
        KeyButton(
            text = key,
            modifier = Modifier.weight(1f),
            onClick = { onKeyPress(key.lowercase()) }
        )
    }
}

@Composable
fun KeyButton(
    text: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Button(
        onClick = onClick,
        modifier = modifier
            .height(48.dp)
            .padding(2.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = MaterialTheme.colorScheme.primaryContainer
        ),
        shape = RoundedCornerShape(8.dp)
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.bodyLarge
        )
    }
}
```

---

## Testing Checklist

- [ ] Keyboard appears in device settings
- [ ] Can switch to custom keyboard
- [ ] Keys produce correct input
- [ ] Suggestions appear for common words
- [ ] Hover panel triggers on keywords
- [ ] Learning captures typed phrases
- [ ] Vector search returns relevant results (<30ms)
- [ ] No crashes when typing rapidly
- [ ] Privacy filters work (passwords, credit cards)
- [ ] Works across different apps
- [ ] Battery usage <2% per day
- [ ] Memory usage <100MB

---

## Common Issues & Solutions

### Issue: Extension won't load
```kotlin
// Solution: Check if libmurkysql.so is in correct location
// app/src/main/jniLibs/arm64-v8a/libmurkysql.so
// app/src/main/jniLibs/armeabi-v7a/libmurkysql.so

// Verify at runtime:
try {
    db.loadExtension("libmurkysql")
    Log.d("DB", "murkysql loaded successfully")
} catch (e: Exception) {
    Log.e("DB", "Failed to load murkysql", e)
}
```

### Issue: Slow suggestions
```kotlin
// Solution: Add caching
class EmbeddingCache {
    private val cache = LruCache<String, FloatArray>(100)
    
    fun get(text: String, generator: () -> FloatArray): FloatArray {
        return cache.get(text) ?: generator().also { cache.put(text, it) }
    }
}
```

### Issue: High memory usage
```kotlin
// Solution: Use quantized embeddings
fun quantizeToF16(embedding: FloatArray): ByteArray {
    // Convert f32 → f16 (50% memory savings)
    return embedding.map { Float16(it) }.toByteArray()
}
```

---

## Performance Optimization Tips

1. **Debounce suggestions** - Wait 50-100ms before searching
2. **Cache embeddings** - LRU cache for recent queries
3. **Background learning** - Process in WorkManager, not UI thread
4. **Limit database size** - Keep only 10K most frequent phrases
5. **Use f16 quantization** - Halve memory usage with minimal accuracy loss
6. **Batch operations** - Learn multiple phrases at once
7. **Index tuning** - Adjust HNSW parameters (m, ef_search) for your dataset
